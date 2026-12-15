"""Independent JIT loader and GPU physical layout for lossless `bitmap_bf16` (SM86+).

Physical layout per row (along K, partitioned into 1D blocks of `k_group=256` or `128`):
- `sign_mant`: `uint8 [N, num_k_blocks, k_group]` (`((u16 >> 8) & 0x80) | (u16 & 0x7F)`).
- `exp_bitmap`: `uint32 [N, num_k_blocks, k_group // 16]` (16 consecutive 2-bit codes per word;
  `0..2` select `exp_dict[..., code]`, `3` marks an escaped exponent).
- `exp_dict`: `uint8 [N, 3]` (per-row Top-3 BF16 exponents) or `uint8 [3]` (per-matrix Top-3).
- `escape_exps`: `uint8 [num_escapes]` raw 8-bit exponents in `(row, k_block, k_in_block)` order.
- `block_escape_offsets`: `uint32 [N * num_k_blocks + 1]` monotonic block offsets + end sentinel.

All `torch` imports are strictly deferred so the pure-CPU workspace gate runs without PyTorch.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bitloom_core.bitmap import BITMAP_ESCAPE_CODE, BitmapBf16BlockPack
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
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

_LOADED_BITMAP_SO_PATH: Path | None = None
_GPU_ROW_CHUNK = 16384


def csrc_bitmap_bf16_dir() -> Path:
    """Return the directory containing `bitmap_bf16` CUDA/C++ extension sources."""
    return csrc_dir_for("bitmap_bf16")


def is_bitmap_bf16_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    return is_kernel_extension_cuda_available(
        "bitmap_bf16",
        loaded_so_path=_LOADED_BITMAP_SO_PATH,
        min_sm=min_sm,
    )


def load_bitmap_bf16_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled `bitloom::bitmap_bf16_gemm` CUDA library."""
    global _LOADED_BITMAP_SO_PATH
    if _LOADED_BITMAP_SO_PATH is not None and not force_rebuild:
        return _LOADED_BITMAP_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom bitmap_bf16 kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom bitmap_bf16 CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            "bitmap_bf16",
            target_arch=arch,
            source_dir=csrc_bitmap_bf16_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_BITMAP_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        "bitmap_bf16",
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_BITMAP_SO_PATH = so_path
    return so_path


def _lookup_tensor(tensors: Mapping[str, Any], suffix: str, prefix: str) -> Any | None:
    if prefix:
        key = f"{prefix}.{suffix}"
        if key in tensors:
            return tensors[key]
    return tensors.get(suffix)


@dataclass(frozen=True)
class BitmapBf16GpuWeight:
    """Packed GPU weight representation for fused SM86 lossless `bitmap_bf16` GEMM."""

    sign_mant: Any  # torch.Tensor [N, num_k_blocks, k_group], uint8
    exp_bitmap: Any  # torch.Tensor [N, num_k_blocks, k_group // 16], uint32
    exp_dict: Any  # torch.Tensor [N, 3] or [3], uint8
    escape_exps: Any  # torch.Tensor [num_escapes], uint8
    block_escape_offsets: Any  # torch.Tensor [N * num_k_blocks + 1], uint32
    out_features: int
    in_features: int
    k_group: int = 256

    @property
    def per_row_dict(self) -> bool:
        return int(self.exp_dict.ndim) == 2

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def num_escapes(self) -> int:
        return int(self.escape_exps.numel())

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
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        """Compression ratio relative to 16-bit dense BF16."""
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0

    def to(self, device: Any) -> BitmapBf16GpuWeight:
        """Move all packed weight tensors to the target device."""
        return BitmapBf16GpuWeight(
            sign_mant=self.sign_mant.to(device=device).contiguous(),
            exp_bitmap=self.exp_bitmap.to(device=device).contiguous(),
            exp_dict=self.exp_dict.to(device=device).contiguous(),
            escape_exps=self.escape_exps.to(device=device).contiguous(),
            block_escape_offsets=self.block_escape_offsets.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
        )

    @classmethod
    def from_pack(
        cls,
        pack: BitmapBf16BlockPack,
        *,
        device: Any = "cpu",
    ) -> BitmapBf16GpuWeight:
        """Zero-loss materialization from a pure-Python/NumPy ``BitmapBf16BlockPack``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        rows, cols = pack.rows, pack.cols
        num_kb = pack.num_k_blocks
        k_group = pack.k_group
        bm_words = pack.bitmap_words_per_block

        if rows == 0 or cols == 0:
            sm_t = torch.empty((rows, 0, k_group), dtype=torch.uint8, device=device)
            bm_t = torch.empty((rows, 0, bm_words), dtype=torch.uint32, device=device)
        else:
            sm_np = (
                np.frombuffer(pack.sign_mant, dtype=np.uint8).copy().reshape(rows, num_kb, k_group)
            )
            bm_np = (
                np.frombuffer(pack.exp_bitmap, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, bm_words)
            )
            sm_t = torch.from_numpy(sm_np).to(device=device).contiguous()
            bm_t = torch.from_numpy(bm_np).to(device=device).contiguous()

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
            out_features=rows,
            in_features=cols,
            k_group=k_group,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        prefix: str = "",
        in_features: int | None = None,
        device: Any = None,
    ) -> BitmapBf16GpuWeight:
        """Zero-conversion loader from exported BitLoom `bitmap_bf16` checkpoint tensors."""
        import torch  # noqa: PLC0415

        sign_mant = _lookup_tensor(tensors, TENSOR_SUFFIX_SIGN_MANT, prefix)
        exp_bitmap = _lookup_tensor(tensors, TENSOR_SUFFIX_EXP_BITMAP, prefix)
        exp_dict = _lookup_tensor(tensors, TENSOR_SUFFIX_EXP_DICT, prefix)
        escape_exps = _lookup_tensor(tensors, TENSOR_SUFFIX_ESCAPE_EXPS, prefix)
        block_offsets = _lookup_tensor(tensors, TENSOR_SUFFIX_BLOCK_OFFSETS, prefix)

        if (
            sign_mant is None
            or exp_bitmap is None
            or exp_dict is None
            or escape_exps is None
            or block_offsets is None
        ):
            raise KeyError(
                f"Missing required bitmap_bf16 packed tensors for prefix={prefix!r}; expected "
                f"{TENSOR_SUFFIX_SIGN_MANT}, {TENSOR_SUFFIX_EXP_BITMAP}, "
                f"{TENSOR_SUFFIX_EXP_DICT}, {TENSOR_SUFFIX_ESCAPE_EXPS}, and "
                f"{TENSOR_SUFFIX_BLOCK_OFFSETS}"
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

        if sm_t.ndim != 3:
            raise ValueError(
                f"sign_mant must be 3D [N, kb, k_group], got shape {tuple(sm_t.shape)}"
            )
        if bm_t.ndim != 3:
            raise ValueError(f"exp_bitmap must be 3D [N, kb, words], got shape {tuple(bm_t.shape)}")
        if ed_t.ndim not in (1, 2):
            raise ValueError(f"exp_dict must be 1D [3] or 2D [N, 3], got shape {tuple(ed_t.shape)}")
        if ee_t.ndim != 1:
            raise ValueError(f"escape_exps must be 1D [E], got shape {tuple(ee_t.shape)}")
        if bo_t.ndim != 1:
            raise ValueError(
                f"block_escape_offsets must be 1D [N * kb + 1], got shape {tuple(bo_t.shape)}"
            )

        out_features = int(sm_t.shape[0])
        num_kb = int(sm_t.shape[1])
        k_group = int(sm_t.shape[2])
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

        expected_bo_len = out_features * num_kb + 1
        if int(bo_t.shape[0]) != expected_bo_len:
            raise ValueError(
                f"block_escape_offsets length ({bo_t.shape[0]}) != N * kb + 1 ({expected_bo_len})"
            )

        resolved_in = int(in_features) if in_features is not None else num_kb * k_group
        if out_features > 0 and resolved_in > 0:
            expected_kb = (resolved_in + k_group - 1) // k_group
            if expected_kb != num_kb:
                raise ValueError(
                    f"in_features={resolved_in} with k_group={k_group} expects {expected_kb} "
                    f"K-blocks, but sign_mant has {num_kb}"
                )

        return cls(
            sign_mant=sm_t,
            exp_bitmap=bm_t,
            exp_dict=ed_t,
            escape_exps=ee_t,
            block_escape_offsets=bo_t,
            out_features=out_features,
            in_features=resolved_in,
            k_group=k_group,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        prefix: str,
        *,
        in_features: int | None = None,
        device: str = "cpu",
    ) -> BitmapBf16GpuWeight:
        """Zero-conversion mmap load of a single layer directly from a `.safetensors` file."""
        from safetensors import safe_open  # noqa: PLC0415

        needed_suffixes = (
            TENSOR_SUFFIX_SIGN_MANT,
            TENSOR_SUFFIX_EXP_BITMAP,
            TENSOR_SUFFIX_EXP_DICT,
            TENSOR_SUFFIX_ESCAPE_EXPS,
            TENSOR_SUFFIX_BLOCK_OFFSETS,
        )
        loaded: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device=device) as fh:
            keys = set(fh.keys())
            for suffix in needed_suffixes:
                full_key = f"{prefix}.{suffix}" if prefix else suffix
                if full_key not in keys:
                    raise KeyError(f"Tensor {full_key!r} not found in {path}")
                loaded[full_key] = fh.get_tensor(full_key)

        return cls.from_tensors(loaded, prefix=prefix, in_features=in_features, device=device)


def pack_bitmap_bf16_for_gpu(
    weight: torch.Tensor,
    *,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapBf16GpuWeight:
    """Pack a `[N, K]` BF16 (or raw uint16/int16/float) matrix into SM86 `BitmapBf16GpuWeight`.

    Supports both CPU and CUDA `torch.Tensor` inputs and matches
    `bitloom_core.bitmap.pack_bitmap_bf16_matrix` byte-for-byte.
    """
    import torch  # noqa: PLC0415

    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {tuple(weight.shape)}")

    if weight.dtype == torch.bfloat16 or weight.dtype in (torch.uint16, torch.int16):
        raw_i16 = weight.contiguous().view(torch.int16)
    elif weight.is_floating_point():
        raw_i16 = weight.to(dtype=torch.bfloat16).contiguous().view(torch.int16)
    else:
        raise TypeError(
            f"pack_bitmap_bf16_for_gpu expects bfloat16/float or raw uint16/int16 tensor, "
            f"got dtype {weight.dtype}"
        )

    n_rows, k_cols = int(raw_i16.shape[0]), int(raw_i16.shape[1])
    device = weight.device
    bm_words_per_block = k_group // 16

    if n_rows == 0 or k_cols == 0:
        base_dict = torch.tensor([0, 1, 2], dtype=torch.uint8, device=device)
        empty_dict = (
            base_dict.unsqueeze(0).expand(n_rows, 3).contiguous() if per_row_dict else base_dict
        )
        return BitmapBf16GpuWeight(
            sign_mant=torch.empty((n_rows, 0, k_group), dtype=torch.uint8, device=device),
            exp_bitmap=torch.empty(
                (n_rows, 0, bm_words_per_block), dtype=torch.uint32, device=device
            ),
            exp_dict=empty_dict,
            escape_exps=torch.empty((0,), dtype=torch.uint8, device=device),
            block_escape_offsets=torch.zeros((1,), dtype=torch.uint32, device=device),
            out_features=n_rows,
            in_features=k_cols,
            k_group=k_group,
        )

    num_k_blocks = (k_cols + k_group - 1) // k_group
    k_padded = num_k_blocks * k_group
    tie_bias = 255 - torch.arange(256, dtype=torch.int64, device=device)
    shifts = torch.arange(16, dtype=torch.int64, device=device) * 2

    global_dict: torch.Tensor | None = None
    if not per_row_dict:
        g_counts = torch.zeros((256,), dtype=torch.int64, device=device)
        for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
            sub_u16 = raw_i16[r0 : min(r0 + _GPU_ROW_CHUNK, n_rows)].to(torch.int32) & 0xFFFF
            sub_exps = ((sub_u16 >> 7) & 0xFF).reshape(-1)
            g_counts += torch.bincount(sub_exps, minlength=256).to(torch.int64)
        g_scores = (g_counts << 8) + tie_bias
        top3_idx = torch.topk(g_scores, k=3, largest=True, sorted=True).indices
        global_dict = top3_idx.to(torch.uint8).contiguous()
        exp_dict_out = global_dict
    else:
        exp_dict_out = torch.empty((n_rows, 3), dtype=torch.uint8, device=device)

    sign_mant_out = torch.empty((n_rows, num_k_blocks, k_group), dtype=torch.uint8, device=device)
    exp_bitmap_out = torch.empty(
        (n_rows, num_k_blocks, bm_words_per_block), dtype=torch.uint32, device=device
    )
    esc_parts: list[torch.Tensor] = []
    block_counts_out = torch.empty((n_rows * num_k_blocks,), dtype=torch.int64, device=device)

    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        rn = r1 - r0
        sub_u16 = raw_i16[r0:r1].to(torch.int32) & 0xFFFF
        sub_exps_i32 = (sub_u16 >> 7) & 0xFF
        sub_exps_u8 = sub_exps_i32.to(torch.uint8)
        sub_sm = (((sub_u16 >> 8) & 0x80) | (sub_u16 & 0x7F)).to(torch.uint8)

        if per_row_dict:
            rcounts = torch.zeros((rn, 256), dtype=torch.int64, device=device)
            ones = torch.ones((rn, k_cols), dtype=torch.int64, device=device)
            rcounts.scatter_add_(1, sub_exps_i32.to(torch.int64), ones)
            rscores = (rcounts << 8) + tie_bias.unsqueeze(0)
            sub_dict = torch.topk(rscores, k=3, dim=1, largest=True, sorted=True).indices.to(
                torch.uint8
            )
            exp_dict_out[r0:r1] = sub_dict
            d0 = sub_dict[:, 0:1]
            d1 = sub_dict[:, 1:2]
            d2 = sub_dict[:, 2:3]
        else:
            assert global_dict is not None
            d0 = global_dict[0]
            d1 = global_dict[1]
            d2 = global_dict[2]

        codes = torch.full((rn, k_cols), BITMAP_ESCAPE_CODE, dtype=torch.int64, device=device)
        codes = torch.where(sub_exps_u8 == d2, torch.full_like(codes, 2), codes)
        codes = torch.where(sub_exps_u8 == d1, torch.full_like(codes, 1), codes)
        codes = torch.where(sub_exps_u8 == d0, torch.zeros_like(codes), codes)

        if k_padded > k_cols:
            sm_pad = torch.zeros((rn, k_padded), dtype=torch.uint8, device=device)
            sm_pad[:, :k_cols] = sub_sm
            codes_pad = torch.zeros((rn, k_padded), dtype=torch.int64, device=device)
            codes_pad[:, :k_cols] = codes
            exps_pad = torch.zeros((rn, k_padded), dtype=torch.uint8, device=device)
            exps_pad[:, :k_cols] = sub_exps_u8
        else:
            sm_pad = sub_sm
            codes_pad = codes
            exps_pad = sub_exps_u8

        sign_mant_out[r0:r1] = sm_pad.view(rn, num_k_blocks, k_group)
        codes_4d = codes_pad.view(rn, num_k_blocks, bm_words_per_block, 16)
        exp_bitmap_out[r0:r1] = (codes_4d << shifts).sum(dim=-1).to(torch.uint32)

        is_esc = codes_pad == BITMAP_ESCAPE_CODE
        esc_parts.append(exps_pad[is_esc])
        b0 = r0 * num_k_blocks
        b1 = r1 * num_k_blocks
        block_counts_out[b0:b1] = is_esc.view(rn * num_k_blocks, k_group).sum(
            dim=-1, dtype=torch.int64
        )

    escape_exps = (
        torch.cat(esc_parts, dim=0).contiguous()
        if len(esc_parts) > 1
        else esc_parts[0].contiguous()
    )
    offsets_i64 = torch.empty((n_rows * num_k_blocks + 1,), dtype=torch.int64, device=device)
    offsets_i64[0] = 0
    torch.cumsum(block_counts_out, dim=0, out=offsets_i64[1:])
    block_escape_offsets = offsets_i64.to(torch.uint32).contiguous()

    return BitmapBf16GpuWeight(
        sign_mant=sign_mant_out.contiguous(),
        exp_bitmap=exp_bitmap_out.contiguous(),
        exp_dict=exp_dict_out.contiguous(),
        escape_exps=escape_exps,
        block_escape_offsets=block_escape_offsets,
        out_features=n_rows,
        in_features=k_cols,
        k_group=k_group,
    )


def unpack_bitmap_bf16_from_gpu(
    packed: BitmapBf16GpuWeight,
    *,
    as_u16: bool = False,
) -> torch.Tensor:
    """Reference 0-bit lossless unpacker for ``BitmapBf16GpuWeight``.

    Returns `[N, K]` `torch.bfloat16` when `as_u16=False`, or `torch.uint16` when `as_u16=True`.
    """
    import torch  # noqa: PLC0415

    n_rows = packed.out_features
    k_cols = packed.in_features
    device = packed.sign_mant.device

    if n_rows == 0 or k_cols == 0:
        dtype = torch.uint16 if as_u16 else torch.bfloat16
        return torch.empty((n_rows, k_cols), dtype=dtype, device=device)

    num_k_blocks = int(packed.sign_mant.shape[1])
    k_group = packed.k_group
    expected_offsets_len = n_rows * num_k_blocks + 1
    if (
        packed.block_escape_offsets.ndim != 1
        or int(packed.block_escape_offsets.numel()) != expected_offsets_len
    ):
        raise ValueError(
            f"block_escape_offsets must have shape ({expected_offsets_len},), "
            f"got {tuple(packed.block_escape_offsets.shape)}"
        )

    offsets_i64 = packed.block_escape_offsets.to(torch.int64)
    if int(offsets_i64[0].item()) != 0 or int(offsets_i64[-1].item()) != int(
        packed.escape_exps.numel()
    ):
        raise ValueError(
            f"Corrupt block_escape_offsets sentinel: start={int(offsets_i64[0].item())}, "
            f"end={int(offsets_i64[-1].item())}, num_escapes={int(packed.escape_exps.numel())}"
        )

    shifts = torch.arange(16, device=device, dtype=torch.int64) * 2
    dict_i32 = packed.exp_dict.to(torch.int32)
    has_escapes = int(packed.escape_exps.numel()) > 0
    esc_i32 = packed.escape_exps.to(torch.int32) if has_escapes else None
    blk_offsets_2d = offsets_i64[:-1].view(n_rows, num_k_blocks)
    raw_i16 = torch.empty((n_rows, k_cols), dtype=torch.int16, device=device)

    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        rn = r1 - r0
        words_i64 = packed.exp_bitmap[r0:r1].to(torch.int64)
        codes = ((words_i64.unsqueeze(-1) >> shifts) & 0x3).reshape(rn, num_k_blocks, k_group)
        is_esc = codes == BITMAP_ESCAPE_CODE

        safe_codes = torch.clamp(codes, max=2)
        if dict_i32.ndim == 2:
            dict_exp = torch.gather(
                dict_i32[r0:r1], 1, safe_codes.reshape(rn, num_k_blocks * k_group)
            ).view(rn, num_k_blocks, k_group)
        else:
            dict_exp = dict_i32[safe_codes]

        if esc_i32 is not None:
            local_idx = torch.cumsum(is_esc.to(torch.int64), dim=-1) - 1
            esc_indices = blk_offsets_2d[r0:r1].unsqueeze(-1) + local_idx
            safe_idx = torch.where(is_esc, esc_indices, torch.zeros_like(esc_indices))
            esc_vals = esc_i32[safe_idx]
            exps_pad = torch.where(is_esc, esc_vals, dict_exp)
        else:
            if bool(is_esc.any().item()):
                raise ValueError("Corrupt BitmapBf16GpuWeight: escape code found with empty stream")
            exps_pad = dict_exp

        sm_i32 = (
            packed.sign_mant[r0:r1].to(torch.int32).reshape(rn, num_k_blocks * k_group)[:, :k_cols]
        )
        exp_i32 = exps_pad.reshape(rn, num_k_blocks * k_group)[:, :k_cols]
        u16_i32 = ((sm_i32 & 0x80) << 8) | (exp_i32 << 7) | (sm_i32 & 0x7F)
        raw_i16[r0:r1] = u16_i32.to(torch.int16)

    if as_u16:
        return raw_i16.view(torch.uint16)
    return raw_i16.view(torch.bfloat16)


# ---------------------------------------------------------------------------
# Format v2 ("0.2"): `bitmap_bf16_v2` Dual-Stream (B1..B3) & Merged (B4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BitmapBf16V2GpuWeight:
    """Packed GPU weight representation for Format v2 dual-stream ``bitmap_bf16_v2``."""

    sign_mant: Any  # torch.Tensor [N, kb, k_group], uint8
    exp_bitmap: Any  # torch.Tensor [N, kb, k_group // 16], uint32
    exp_dict: Any  # torch.Tensor [N, 10] or [10], uint8
    l2_exp_indices: Any  # torch.Tensor [pad4(L2)], uint8
    l2_page_bases: Any  # torch.Tensor [(B // 256) + 1], uint32
    l2_local_u16: Any  # torch.Tensor [B + 1], uint16
    l3_escape_exps: Any  # torch.Tensor [E2], uint8
    l3_page_bases: Any  # torch.Tensor [(B // 256) + 1], uint32
    l3_local_u16: Any  # torch.Tensor [B + 1], uint16
    out_features: int
    in_features: int
    k_group: int = 256

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def total_bytes(self) -> int:
        return (
            int(self.sign_mant.numel() * self.sign_mant.element_size())
            + int(self.exp_bitmap.numel() * self.exp_bitmap.element_size())
            + int(self.exp_dict.numel() * self.exp_dict.element_size())
            + int(self.l2_exp_indices.numel() * self.l2_exp_indices.element_size())
            + int(self.l2_page_bases.numel() * self.l2_page_bases.element_size())
            + int(self.l2_local_u16.numel() * self.l2_local_u16.element_size())
            + int(self.l3_escape_exps.numel() * self.l3_escape_exps.element_size())
            + int(self.l3_page_bases.numel() * self.l3_page_bases.element_size())
            + int(self.l3_local_u16.numel() * self.l3_local_u16.element_size())
        )

    def effective_bpw(self) -> float:
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> BitmapBf16V2GpuWeight:
        return BitmapBf16V2GpuWeight(
            sign_mant=self.sign_mant.to(device=device).contiguous(),
            exp_bitmap=self.exp_bitmap.to(device=device).contiguous(),
            exp_dict=self.exp_dict.to(device=device).contiguous(),
            l2_exp_indices=self.l2_exp_indices.to(device=device).contiguous(),
            l2_page_bases=self.l2_page_bases.to(device=device).contiguous(),
            l2_local_u16=self.l2_local_u16.to(device=device).contiguous(),
            l3_escape_exps=self.l3_escape_exps.to(device=device).contiguous(),
            l3_page_bases=self.l3_page_bases.to(device=device).contiguous(),
            l3_local_u16=self.l3_local_u16.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
        )

    @classmethod
    def from_pack(cls, pack: Any, *, device: Any = "cpu") -> BitmapBf16V2GpuWeight:
        """Zero-loss materialization from ``bitloom_core.format_v2.BitmapBf16V2BlockPack``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        rows, cols = int(pack.rows), int(pack.cols)
        num_kb = int(pack.num_k_blocks)
        k_group = int(pack.k_group)
        bm_words = int(pack.bitmap_words_per_block)

        if rows == 0 or cols == 0:
            sm_t = torch.empty((rows, 0, k_group), dtype=torch.uint8, device=device)
            bm_t = torch.empty((rows, 0, bm_words), dtype=torch.uint32, device=device)
        else:
            sm_np = (
                np.frombuffer(pack.sign_mant, dtype=np.uint8).copy().reshape(rows, num_kb, k_group)
            )
            bm_np = (
                np.frombuffer(pack.exp_bitmap, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, bm_words)
            )
            sm_t = torch.from_numpy(sm_np).to(device=device).contiguous()
            bm_t = torch.from_numpy(bm_np).to(device=device).contiguous()

        dict_np = np.frombuffer(pack.exp_dict, dtype=np.uint8).copy()
        dict_shape = (rows, 10) if pack.per_row_dict else (10,)
        ed_t = torch.from_numpy(dict_np.reshape(dict_shape)).to(device=device).contiguous()
        l2_t = (
            torch.from_numpy(np.frombuffer(pack.l2_exp_indices, dtype=np.uint8).copy())
            .to(device=device)
            .contiguous()
        )
        l2_pb_t = (
            torch.from_numpy(np.asarray(pack.l2_offsets.page_bases, dtype=np.uint32))
            .to(device=device)
            .contiguous()
        )
        l2_loc_t = (
            torch.from_numpy(np.asarray(pack.l2_offsets.local_offsets, dtype=np.uint16))
            .to(device=device)
            .contiguous()
        )
        l3_t = (
            torch.from_numpy(np.frombuffer(pack.l3_escape_exps, dtype=np.uint8).copy())
            .to(device=device)
            .contiguous()
        )
        l3_pb_t = (
            torch.from_numpy(np.asarray(pack.l3_offsets.page_bases, dtype=np.uint32))
            .to(device=device)
            .contiguous()
        )
        l3_loc_t = (
            torch.from_numpy(np.asarray(pack.l3_offsets.local_offsets, dtype=np.uint16))
            .to(device=device)
            .contiguous()
        )
        return cls(
            sign_mant=sm_t,
            exp_bitmap=bm_t,
            exp_dict=ed_t,
            l2_exp_indices=l2_t,
            l2_page_bases=l2_pb_t,
            l2_local_u16=l2_loc_t,
            l3_escape_exps=l3_t,
            l3_page_bases=l3_pb_t,
            l3_local_u16=l3_loc_t,
            out_features=rows,
            in_features=cols,
            k_group=k_group,
        )


@dataclass(frozen=True)
class BitmapBf16V2MergedGpuWeight:
    """W068 B4 merged-stream prototype weight: single ``[packed L2][pos0, raw0]...`` stream."""

    sign_mant: Any  # torch.Tensor [N, kb, k_group], uint8
    exp_bitmap: Any  # torch.Tensor [N, kb, k_group // 16], uint32
    exp_dict: Any  # torch.Tensor [N, 10] or [10], uint8
    merged_stream: Any  # torch.Tensor [pad4(L)], uint8
    merged_page_bases: Any  # torch.Tensor [(B // 64) + 1], uint32
    merged_local_u16: Any  # torch.Tensor [B + 1], uint16
    out_features: int
    in_features: int
    k_group: int = 256

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def total_bytes(self) -> int:
        return (
            int(self.sign_mant.numel() * self.sign_mant.element_size())
            + int(self.exp_bitmap.numel() * self.exp_bitmap.element_size())
            + int(self.exp_dict.numel() * self.exp_dict.element_size())
            + int(self.merged_stream.numel() * self.merged_stream.element_size())
            + int(self.merged_page_bases.numel() * self.merged_page_bases.element_size())
            + int(self.merged_local_u16.numel() * self.merged_local_u16.element_size())
        )

    def effective_bpw(self) -> float:
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> BitmapBf16V2MergedGpuWeight:
        return BitmapBf16V2MergedGpuWeight(
            sign_mant=self.sign_mant.to(device=device).contiguous(),
            exp_bitmap=self.exp_bitmap.to(device=device).contiguous(),
            exp_dict=self.exp_dict.to(device=device).contiguous(),
            merged_stream=self.merged_stream.to(device=device).contiguous(),
            merged_page_bases=self.merged_page_bases.to(device=device).contiguous(),
            merged_local_u16=self.merged_local_u16.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
        )


def pack_bitmap_bf16_v2_pair_for_gpu(
    weight_bf16: Any,
    *,
    k_group: int = 256,
    per_row_dict: bool | None = None,
    device: Any | None = None,
) -> tuple[BitmapBf16V2GpuWeight, BitmapBf16V2MergedGpuWeight]:
    """Fast vectorized packer producing BOTH dual-stream ``BitmapBf16V2GpuWeight`` and
    W068 B4 ``BitmapBf16V2MergedGpuWeight`` sharing ``sign_mant``/``exp_bitmap``/``exp_dict``.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_core.format_v2 import (  # noqa: PLC0415
        BITMAP_V2_L2_ESCAPE_CODE,
        BITMAP_V2_PER_MATRIX_DICT_MAX_COLS,
        BITMAP_V2_TOTAL_DICT_SIZE,
        HIERARCHICAL_PAGE_BLOCKS,
        padded_varstream_byte_len,
    )

    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    w_t = torch.as_tensor(weight_bf16)
    if w_t.ndim != 2:
        raise ValueError(f"weight_bf16 must be 2D [N, K], got {tuple(w_t.shape)}")
    target_dev = device if device is not None else w_t.device
    if w_t.dtype == torch.bfloat16:
        u16_np = w_t.detach().to("cpu").contiguous().view(torch.uint16).numpy()
    elif w_t.dtype == torch.uint16:
        u16_np = w_t.detach().to("cpu").contiguous().numpy()
    else:
        u16_np = (
            w_t.detach().to("cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()
        )

    rows, cols = u16_np.shape
    use_per_row = (
        (cols > BITMAP_V2_PER_MATRIX_DICT_MAX_COLS) if per_row_dict is None else bool(per_row_dict)
    )
    num_kb = (cols + k_group - 1) // k_group if (rows and cols) else 0
    bm_words = k_group // 16
    num_blocks = rows * num_kb

    if rows == 0 or cols == 0:
        default_dict = np.arange(BITMAP_V2_TOTAL_DICT_SIZE, dtype=np.uint8)
        ed_np = np.tile(default_dict, (rows, 1)) if use_per_row else default_dict
        sm_t = torch.empty((rows, 0, k_group), dtype=torch.uint8, device=target_dev)
        bm_t = torch.empty((rows, 0, bm_words), dtype=torch.uint32, device=target_dev)
        ed_t = torch.from_numpy(ed_np).to(device=target_dev).contiguous()
        z0 = torch.empty((0,), dtype=torch.uint8, device=target_dev)
        pb0 = torch.zeros((1,), dtype=torch.uint32, device=target_dev)
        loc0 = torch.zeros((1,), dtype=torch.uint16, device=target_dev)
        dual = BitmapBf16V2GpuWeight(
            sm_t,
            bm_t,
            ed_t,
            z0,
            pb0,
            loc0,
            z0.clone(),
            pb0.clone(),
            loc0.clone(),
            rows,
            cols,
            k_group,
        )
        merged = BitmapBf16V2MergedGpuWeight(
            sm_t, bm_t, ed_t, z0.clone(), pb0.clone(), loc0.clone(), rows, cols, k_group
        )
        return dual, merged

    exps = ((u16_np >> 7) & 0xFF).astype(np.uint8)
    sm_raw = (((u16_np >> 8) & 0x80) | (u16_np & 0x7F)).astype(np.uint8)

    # Top-10 exponent dict sorted deterministically by (-count, exp)
    if not use_per_row:
        cnt = np.bincount(exps.reshape(-1), minlength=256)
        order = np.lexsort((np.arange(256), -cnt))[:10].astype(np.uint8)
        dict_np = order
        inv_lut = np.full(256, 10, dtype=np.uint8)
        inv_lut[order] = np.arange(10, dtype=np.uint8)
        code10 = inv_lut[exps]
    else:
        # Vectorized per-row Top-10 via torch on GPU/CPU or fast NumPy bincount
        dict_np = np.empty((rows, 10), dtype=np.uint8)
        code10 = np.full((rows, cols), 10, dtype=np.uint8)
        exps_t = torch.from_numpy(exps)
        # Fast vectorized histogram in chunks using scatter_add_
        chunk = 4096
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            rn = r1 - r0
            ec = exps_t[r0:r1].to(torch.int64)
            hist = torch.zeros((rn, 256), dtype=torch.int32)
            hist.scatter_add_(1, ec, torch.ones_like(ec, dtype=torch.int32))
            # Tie-break smaller exponent first: score = count * 256 + (255 - exp)
            tie = torch.arange(255, -1, -1, dtype=torch.int64).unsqueeze(0)
            scores = hist.to(torch.int64) * 256 + tie
            top10 = torch.topk(scores, 10, dim=1, largest=True, sorted=True).indices.to(torch.uint8)
            dict_np[r0:r1] = top10.numpy()
            # Vectorized code assignment: compare against 10 dict entries
            d_exp = top10.unsqueeze(2)  # [rn, 10, 1]
            e_exp = exps_t[r0:r1].unsqueeze(1)  # [rn, 1, cols]
            matches = e_exp == d_exp  # [rn, 10, cols]
            any_m = matches.any(dim=1)
            idx_m = matches.to(torch.uint8).argmax(dim=1).to(torch.uint8)
            code10[r0:r1] = torch.where(any_m, idx_m, torch.full_like(idx_m, 10)).numpy()

    pad_cols = num_kb * k_group
    if pad_cols != cols:
        sm_pad = np.zeros((rows, pad_cols), dtype=np.uint8)
        sm_pad[:, :cols] = sm_raw
        c10_pad = np.zeros((rows, pad_cols), dtype=np.uint8)
        c10_pad[:, :cols] = code10
        exps_pad = np.zeros((rows, pad_cols), dtype=np.uint8)
        exps_pad[:, :cols] = exps
    else:
        sm_pad = sm_raw
        c10_pad = code10
        exps_pad = exps

    sm_3d = sm_pad.reshape(rows, num_kb, k_group)
    l1_codes = np.minimum(c10_pad, 3).astype(np.uint32)
    bm_shifts = (np.arange(16, dtype=np.uint32) * 2).reshape(1, 1, 1, 16)
    bm_3d = np.bitwise_or.reduce(
        l1_codes.reshape(rows, num_kb, bm_words, 16) << bm_shifts, axis=-1
    ).astype(np.uint32)

    c10_blk = c10_pad.reshape(num_blocks, k_group)
    exps_blk = exps_pad.reshape(num_blocks, k_group)
    is_l1_esc = c10_blk >= 3
    e1_counts = is_l1_esc.sum(axis=1, dtype=np.int32)
    l2_byte_counts = (e1_counts * 3 + 7) // 8

    is_l3 = c10_blk >= 10
    e3_counts = is_l3.sum(axis=1, dtype=np.int32)
    merged_byte_counts = l2_byte_counts + 2 * e3_counts

    # Cumulative offsets
    l2_cum = np.empty(num_blocks + 1, dtype=np.uint64)
    l2_cum[0] = 0
    np.cumsum(l2_byte_counts, out=l2_cum[1:])
    l3_cum = np.empty(num_blocks + 1, dtype=np.uint64)
    l3_cum[0] = 0
    np.cumsum(e3_counts, out=l3_cum[1:])
    m_cum = np.empty(num_blocks + 1, dtype=np.uint64)
    m_cum[0] = 0
    np.cumsum(merged_byte_counts, out=m_cum[1:])

    def _build_hier(cum: Any, page_blocks: int) -> tuple[Any, Any]:
        n_pages = (num_blocks // page_blocks) + 1
        p_starts = np.arange(n_pages, dtype=np.int64) * page_blocks
        pb = cum[p_starts].astype(np.uint32)
        pids = np.arange(num_blocks + 1, dtype=np.int64) // page_blocks
        loc = (cum - pb[pids].astype(np.uint64)).astype(np.uint16)
        return pb, loc

    l2_pb, l2_loc = _build_hier(l2_cum, HIERARCHICAL_PAGE_BLOCKS)
    l3_pb, l3_loc = _build_hier(l3_cum, HIERARCHICAL_PAGE_BLOCKS)
    m_pb, m_loc = _build_hier(m_cum, 64)

    l2_buf = np.zeros(padded_varstream_byte_len(int(l2_cum[-1])), dtype=np.uint8)
    l3_buf = exps_blk[is_l3].astype(np.uint8, copy=True)
    m_buf = np.zeros(padded_varstream_byte_len(int(m_cum[-1])), dtype=np.uint8)

    # Extract all L1-escaped L2 codes (0..6 or 7) and pack 8 codes -> 3 bytes vectorized per block
    all_l2_codes = np.minimum(c10_blk[is_l1_esc] - 3, BITMAP_V2_L2_ESCAPE_CODE).astype(np.uint64)
    e1_off = np.empty(num_blocks + 1, dtype=np.int64)
    e1_off[0] = 0
    np.cumsum(e1_counts, out=e1_off[1:])
    sh8 = (np.arange(8, dtype=np.uint64) * 3).reshape(1, 8)

    nz_blocks = np.flatnonzero(e1_counts > 0)
    for bi in nz_blocks:
        c = all_l2_codes[e1_off[bi] : e1_off[bi + 1]]
        n = c.size
        n_bytes = int(l2_byte_counts[bi])
        pad_n = ((n + 7) // 8) * 8
        if pad_n != n:
            c_pad = np.zeros(pad_n, dtype=np.uint64)
            c_pad[:n] = c
        else:
            c_pad = c
        packed_u32 = np.bitwise_or.reduce(c_pad.reshape(-1, 8) << sh8, axis=1).astype(np.uint32)
        raw_b = packed_u32.view(np.uint8).reshape(-1, 4)[:, :3].reshape(-1)[:n_bytes]

        l2_s = int(l2_cum[bi])
        l2_buf[l2_s : l2_s + n_bytes] = raw_b

        m_s = int(m_cum[bi])
        m_buf[m_s : m_s + n_bytes] = raw_b
        e3_n = int(e3_counts[bi])
        if e3_n > 0:
            l3_pos = np.flatnonzero(c == BITMAP_V2_L2_ESCAPE_CODE).astype(np.uint8)
            l3_s = int(l3_cum[bi])
            m_tail = m_buf[m_s + n_bytes : m_s + n_bytes + 2 * e3_n]
            m_tail[0::2] = l3_pos
            m_tail[1::2] = l3_buf[l3_s : l3_s + e3_n]

    sm_t = torch.from_numpy(sm_3d.copy()).to(device=target_dev).contiguous()
    bm_t = torch.from_numpy(bm_3d).to(device=target_dev).contiguous()
    ed_t = torch.from_numpy(dict_np.copy()).to(device=target_dev).contiguous()

    dual = BitmapBf16V2GpuWeight(
        sign_mant=sm_t,
        exp_bitmap=bm_t,
        exp_dict=ed_t,
        l2_exp_indices=torch.from_numpy(l2_buf).to(device=target_dev).contiguous(),
        l2_page_bases=torch.from_numpy(l2_pb).to(device=target_dev).contiguous(),
        l2_local_u16=torch.from_numpy(l2_loc).to(device=target_dev).contiguous(),
        l3_escape_exps=torch.from_numpy(l3_buf).to(device=target_dev).contiguous(),
        l3_page_bases=torch.from_numpy(l3_pb).to(device=target_dev).contiguous(),
        l3_local_u16=torch.from_numpy(l3_loc).to(device=target_dev).contiguous(),
        out_features=rows,
        in_features=cols,
        k_group=k_group,
    )
    merged = BitmapBf16V2MergedGpuWeight(
        sign_mant=sm_t,
        exp_bitmap=bm_t,
        exp_dict=ed_t,
        merged_stream=torch.from_numpy(m_buf).to(device=target_dev).contiguous(),
        merged_page_bases=torch.from_numpy(m_pb).to(device=target_dev).contiguous(),
        merged_local_u16=torch.from_numpy(m_loc).to(device=target_dev).contiguous(),
        out_features=rows,
        in_features=cols,
        k_group=k_group,
    )
    return dual, merged


def bitmap_bf16_v2_gemm(
    x: torch.Tensor,
    weight: BitmapBf16V2GpuWeight,
    *,
    variant: int = 2,
) -> torch.Tensor:
    """Execute 0-ULP Format v2 dual-stream ``bitmap_bf16_v2`` GEMM (1=B1, 2=B2, 3=B3)."""
    import torch  # noqa: PLC0415

    load_bitmap_bf16_extension()
    return torch.ops.bitloom.bitmap_bf16_v2_gemm(
        x,
        weight.sign_mant,
        weight.exp_bitmap,
        weight.exp_dict,
        weight.l2_exp_indices,
        weight.l2_page_bases,
        weight.l2_local_u16,
        weight.l3_escape_exps,
        weight.l3_page_bases,
        weight.l3_local_u16,
        int(variant),
    )


def bitmap_bf16_v2_merged_gemm(
    x: torch.Tensor,
    weight: BitmapBf16V2MergedGpuWeight,
) -> torch.Tensor:
    """Execute 0-ULP W068 B4 merged-stream ``bitmap_bf16_v2`` prototype GEMM."""
    import torch  # noqa: PLC0415

    load_bitmap_bf16_extension()
    return torch.ops.bitloom.bitmap_bf16_v2_merged_gemm(
        x,
        weight.sign_mant,
        weight.exp_bitmap,
        weight.exp_dict,
        weight.merged_stream,
        weight.merged_page_bases,
        weight.merged_local_u16,
    )
