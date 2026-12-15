"""Independent JIT loader and GPU weight packing/dequantization for ``qat_mxfp4`` (SM86+).

This module strictly avoids top-level ``torch`` imports so the pure-CPU workspace gate
(``./scripts/verify.sh``) runs without PyTorch installed, and keeps ``qat_mxfp4`` compilation
isolated from ``jit.py`` / ``escape_int6`` to avoid merge conflicts and cross-compilation.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bitloom_core.mxfp4 import (
    BF16_MAX_FINITE_MAG_BITS,
    BF16_QUIET_NAN_BITS,
    E2M1_BASE_BF16_LUT,
    E2M1_BASE_EXP_LUT,
    MXFP4_GROUP_SIZE,
    UE8M0_BIAS,
    UE8M0_NAN,
)
from bitloom_core.schema import TENSOR_SUFFIX_QWEIGHT, TENSOR_SUFFIX_UE8M0_SCALES

from bitloom_kernels.jit import (
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    is_kernel_extension_cuda_available,
    load_prebuilt_extension_so,
)

if TYPE_CHECKING:
    import torch

_LOADED_QAT_MXFP4_SO_PATH: Path | None = None


def csrc_qat_mxfp4_dir() -> Path:
    """Return the directory containing ``qat_mxfp4`` CUDA/C++ extension sources."""
    return csrc_dir_for("qat_mxfp4")


def is_qat_mxfp4_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    return is_kernel_extension_cuda_available(
        "qat_mxfp4",
        loaded_so_path=_LOADED_QAT_MXFP4_SO_PATH,
        min_sm=min_sm,
    )


def load_qat_mxfp4_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled ``bitloom::qat_mxfp4_gemm`` CUDA library."""
    global _LOADED_QAT_MXFP4_SO_PATH
    if _LOADED_QAT_MXFP4_SO_PATH is not None and not force_rebuild:
        return _LOADED_QAT_MXFP4_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom CUDA kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom qat_mxfp4 CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            "qat_mxfp4",
            target_arch=arch,
            source_dir=csrc_qat_mxfp4_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_QAT_MXFP4_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        "qat_mxfp4",
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_QAT_MXFP4_SO_PATH = so_path
    return so_path


def _lookup_tensor(tensors: Mapping[str, Any], suffix: str, prefix: str) -> Any | None:
    if prefix:
        key = f"{prefix}.{suffix}"
        if key in tensors:
            return tensors[key]
    return tensors.get(suffix)


@dataclass(frozen=True)
class QatMxfp4GpuWeight:
    """Packed GPU weight representation for fused SM86 ``qat_mxfp4 -> BF16`` GEMM (4.25 bpw)."""

    qweight: Any  # torch.Tensor [N, K // 8], uint32
    ue8m0_scales: Any  # torch.Tensor [N, K // 32], uint8
    out_features: int
    in_features: int

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def total_bytes(self) -> int:
        return int(self.qweight.numel() * self.qweight.element_size()) + int(
            self.ue8m0_scales.numel() * self.ue8m0_scales.element_size()
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM (4.25 bpw)."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> QatMxfp4GpuWeight:
        """Move packed weight tensors to ``device``."""
        return QatMxfp4GpuWeight(
            qweight=self.qweight.to(device=device).contiguous(),
            ue8m0_scales=self.ue8m0_scales.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        prefix: str = "",
        device: Any = None,
    ) -> QatMxfp4GpuWeight:
        """Zero-conversion loader from exported BitLoom checkpoint tensors."""
        import torch  # noqa: PLC0415

        qweight = _lookup_tensor(tensors, TENSOR_SUFFIX_QWEIGHT, prefix)
        ue8m0_scales = _lookup_tensor(tensors, TENSOR_SUFFIX_UE8M0_SCALES, prefix)
        if qweight is None or ue8m0_scales is None:
            raise KeyError(
                f"Missing required qat_mxfp4 packed tensors for prefix={prefix!r}; expected "
                f"{TENSOR_SUFFIX_QWEIGHT} and {TENSOR_SUFFIX_UE8M0_SCALES}"
            )

        target_dev = (
            device
            if device is not None
            else (qweight.device if hasattr(qweight, "device") else "cpu")
        )
        qw_t = torch.as_tensor(qweight, dtype=torch.uint32, device=target_dev).contiguous()
        sc_t = torch.as_tensor(ue8m0_scales, dtype=torch.uint8, device=target_dev).contiguous()

        if qw_t.ndim != 2:
            raise ValueError(f"qweight must be 2D [N, K // 8], got shape {tuple(qw_t.shape)}")
        if sc_t.ndim != 2:
            raise ValueError(f"ue8m0_scales must be 2D [N, K // 32], got shape {tuple(sc_t.shape)}")

        out_features = int(qw_t.shape[0])
        in_features = int(qw_t.shape[1]) * 8
        if in_features % MXFP4_GROUP_SIZE != 0:
            raise ValueError(
                f"qweight implies in_features={in_features}, not divisible by {MXFP4_GROUP_SIZE}"
            )
        expected_sc_shape = (out_features, in_features // MXFP4_GROUP_SIZE)
        if tuple(sc_t.shape) != expected_sc_shape:
            raise ValueError(
                f"ue8m0_scales shape {tuple(sc_t.shape)} != expected {expected_sc_shape}"
            )

        return cls(
            qweight=qw_t,
            ue8m0_scales=sc_t,
            out_features=out_features,
            in_features=in_features,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        prefix: str,
        *,
        device: str = "cpu",
    ) -> QatMxfp4GpuWeight:
        """Zero-conversion mmap load of a single layer directly from a ``.safetensors`` file."""
        from safetensors import safe_open  # noqa: PLC0415

        loaded: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device=device) as fh:
            keys = set(fh.keys())
            for suffix in (TENSOR_SUFFIX_QWEIGHT, TENSOR_SUFFIX_UE8M0_SCALES):
                full_key = f"{prefix}.{suffix}" if prefix else suffix
                if full_key not in keys:
                    raise KeyError(f"Tensor {full_key!r} not found in {path}")
                loaded[full_key] = fh.get_tensor(full_key)
        return cls.from_tensors(loaded, prefix=prefix, device=device)


def pack_qat_mxfp4_for_gpu(
    e2m1_nibbles_or_qweight: torch.Tensor,
    ue8m0_scales: torch.Tensor,
) -> QatMxfp4GpuWeight:
    """Pack E2M1 codes (``uint8 [N, K]``, ``uint8 [N, K // 2]``, or ``uint32 [N, K // 8]``)
    and ``ue8m0_scales`` (``uint8 [N, K // 32]``) into ``QatMxfp4GpuWeight``.
    """
    import torch  # noqa: PLC0415

    if ue8m0_scales.ndim != 2:
        raise ValueError(
            f"ue8m0_scales must be 2D [N, K // 32], got shape {tuple(ue8m0_scales.shape)}"
        )
    if ue8m0_scales.is_floating_point() or ue8m0_scales.dtype == torch.bool:
        raise TypeError(f"ue8m0_scales must be integer/uint8, got {ue8m0_scales.dtype}")

    n_rows = int(ue8m0_scales.shape[0])
    num_groups = int(ue8m0_scales.shape[1])
    k_cols = num_groups * MXFP4_GROUP_SIZE
    device = e2m1_nibbles_or_qweight.device

    if e2m1_nibbles_or_qweight.ndim != 2 or int(e2m1_nibbles_or_qweight.shape[0]) != n_rows:
        raise ValueError(
            f"e2m1_nibbles_or_qweight must be 2D with {n_rows} rows, "
            f"got {tuple(e2m1_nibbles_or_qweight.shape)}"
        )

    sc_u8 = ue8m0_scales.to(device=device, dtype=torch.uint8).contiguous()

    if e2m1_nibbles_or_qweight.dtype == torch.uint32 and int(e2m1_nibbles_or_qweight.shape[1]) == (
        k_cols // 8
    ):
        qw_u32 = e2m1_nibbles_or_qweight.contiguous()
    elif e2m1_nibbles_or_qweight.dtype == torch.uint8 and int(e2m1_nibbles_or_qweight.shape[1]) == (
        k_cols // 2
    ):
        # Packed byte pairs (float4_e2m1fn_x2): little-endian byte order matches uint32 words.
        b_i64 = e2m1_nibbles_or_qweight.contiguous().view(n_rows, k_cols // 8, 4).to(torch.int64)
        byte_shifts = torch.tensor([0, 8, 16, 24], device=device, dtype=torch.int64)
        qw_u32 = (b_i64 << byte_shifts).sum(dim=-1).to(torch.uint32).contiguous()
    elif int(e2m1_nibbles_or_qweight.shape[1]) == k_cols:
        if e2m1_nibbles_or_qweight.is_floating_point() or e2m1_nibbles_or_qweight.dtype == (
            torch.bool
        ):
            raise TypeError(
                f"unpacked E2M1 nibbles must be integer dtype, got {e2m1_nibbles_or_qweight.dtype}"
            )
        nib_i64 = e2m1_nibbles_or_qweight.to(torch.int64)
        if nib_i64.numel() > 0:
            n_min = int(nib_i64.min().item())
            n_max = int(nib_i64.max().item())
            if n_min < 0 or n_max > 0xF:
                raise ValueError(f"E2M1 nibbles [{n_min}, {n_max}] exceed [0, 15]")
        nib_3d = nib_i64.reshape(n_rows, k_cols // 8, 8)
        shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
        qw_u32 = (nib_3d << shifts).sum(dim=-1).to(torch.uint32).contiguous()
    else:
        raise ValueError(
            f"Unsupported e2m1_nibbles_or_qweight layout {e2m1_nibbles_or_qweight.dtype} "
            f"{tuple(e2m1_nibbles_or_qweight.shape)} for K={k_cols}"
        )

    return QatMxfp4GpuWeight(
        qweight=qw_u32,
        ue8m0_scales=sc_u8,
        out_features=n_rows,
        in_features=k_cols,
    )


def quantize_bf16_to_qat_mxfp4_gpu(weight: torch.Tensor) -> QatMxfp4GpuWeight:
    """Quantize a 2D BF16/FP32 PyTorch weight tensor ``[N, K]`` into ``QatMxfp4GpuWeight``."""
    import torch  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    if not weight.is_floating_point():
        raise TypeError(f"weight must be floating-point, got {weight.dtype}")
    n_rows, k_cols = int(weight.shape[0]), int(weight.shape[1])
    if k_cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires K % {MXFP4_GROUP_SIZE} == 0, got K={k_cols}")

    device = weight.device
    num_groups = k_cols // MXFP4_GROUP_SIZE
    if n_rows == 0 or k_cols == 0:
        return QatMxfp4GpuWeight(
            qweight=torch.empty((n_rows, k_cols // 8), dtype=torch.uint32, device=device),
            ue8m0_scales=torch.empty((n_rows, num_groups), dtype=torch.uint8, device=device),
            out_features=n_rows,
            in_features=k_cols,
        )

    w_bf16 = weight.to(torch.bfloat16).contiguous()
    bf16_bits = (w_bf16.view(torch.int16).to(torch.int32) & 0xFFFF).reshape(
        n_rows, num_groups, MXFP4_GROUP_SIZE
    )
    abs_bits = bf16_bits & 0x7FFF
    has_nan = (abs_bits > 0x7F80).any(dim=-1)
    amax_bits = abs_bits.amax(dim=-1)

    amax_exp = amax_bits >> 7
    amax_mant = amax_bits & 0x7F
    bump = ((amax_exp > 0) & (amax_mant >= 0x60)).to(torch.int32)
    shared_exp = torch.clamp(amax_exp - 2 + bump, 0, 254)
    shared_exp = torch.where(amax_bits == 0, torch.zeros_like(shared_exp), shared_exp)
    shared_exp = torch.where(has_nan, torch.full_like(shared_exp, UE8M0_NAN), shared_exp)
    ue8m0_scales = shared_exp.to(torch.uint8).contiguous()

    vals_f64 = w_bf16.to(torch.float64).reshape(n_rows, num_groups, MXFP4_GROUP_SIZE).abs()
    safe_shift = UE8M0_BIAS - torch.where(
        has_nan, torch.full_like(shared_exp, UE8M0_BIAS), shared_exp
    )
    scaled = torch.ldexp(vals_f64, safe_shift.unsqueeze(-1))

    mag = (
        (scaled > 0.25).to(torch.int32)
        + (scaled >= 0.75).to(torch.int32)
        + (scaled > 1.25).to(torch.int32)
        + (scaled >= 1.75).to(torch.int32)
        + (scaled > 2.50).to(torch.int32)
        + (scaled >= 3.50).to(torch.int32)
        + (scaled > 5.00).to(torch.int32)
    )
    sign_nib = ((bf16_bits >> 15) & 1) << 3
    nibbles = torch.where(
        (mag == 0) | has_nan.unsqueeze(-1),
        torch.zeros_like(mag),
        mag | sign_nib,
    ).reshape(n_rows, k_cols)

    return pack_qat_mxfp4_for_gpu(nibbles.to(torch.uint8), ue8m0_scales)


def dequantize_qat_mxfp4_to_bf16(
    packed: QatMxfp4GpuWeight,
) -> torch.Tensor:
    """Bit-exact zero-FP-multiply reference decoder returning ``torch.bfloat16 [N, K]``."""
    import torch  # noqa: PLC0415

    n_rows = packed.out_features
    k_cols = packed.in_features
    device = packed.qweight.device
    if n_rows == 0 or k_cols == 0:
        return torch.empty((n_rows, k_cols), dtype=torch.bfloat16, device=device)

    words_i64 = packed.qweight.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
    nib_i32 = ((words_i64.unsqueeze(-1) >> shifts) & 0xF).reshape(n_rows, k_cols).to(torch.int32)

    mag = nib_i32 & 0x7
    sign_bit = (nib_i32 & 0x8) << 12

    base_bf16_lut = torch.tensor(E2M1_BASE_BF16_LUT, device=device, dtype=torch.int32)
    base_exp_lut = torch.tensor(E2M1_BASE_EXP_LUT, device=device, dtype=torch.int32)

    sc_i32 = packed.ue8m0_scales.to(torch.int32).repeat_interleave(MXFP4_GROUP_SIZE, dim=1)
    exp_delta = sc_i32 - UE8M0_BIAS
    exp_out = base_exp_lut[mag] + exp_delta

    normal_bits = (base_bf16_lut[nib_i32] + (exp_delta << 7)) & 0xFFFF
    clamped_ovf = sign_bit | BF16_MAX_FINITE_MAG_BITS

    res = torch.where(exp_out >= 255, clamped_ovf, normal_bits)
    res = torch.where((mag == 0) | (exp_out <= 0), torch.zeros_like(res), res)
    res = torch.where(
        sc_i32 == UE8M0_NAN,
        torch.full_like(res, BF16_QUIET_NAN_BITS),
        res,
    )
    signed_i16 = torch.where(res >= 0x8000, res - 0x10000, res).to(torch.int16)
    return signed_i16.view(torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------
# Format v2 ("0.2"): `qat_mxfp4_v2` Top-7 UE8M0 GPU weight & CUDA GEMM (Q1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QatMxfp4V2GpuWeight:
    """Packed GPU weight for Format v2 ``qat_mxfp4_v2`` (fixed E2M1 + Top-7 3-bit UE8M0)."""

    qweight: Any  # torch.Tensor [N, K // 8], uint32
    ue8m0_scale_dict: Any  # torch.Tensor [7], uint8
    ue8m0_scale_indices: Any  # torch.Tensor [N, ceil((K // 32) * 3 / 8)], uint8
    ue8m0_scale_escapes: Any  # torch.Tensor [E_s], uint8
    ue8m0_scale_escape_offsets: Any  # torch.Tensor [N + 1] or [0], uint32
    out_features: int
    in_features: int

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def num_scale_escapes(self) -> int:
        return int(self.ue8m0_scale_escapes.numel())

    @property
    def total_bytes(self) -> int:
        return (
            int(self.qweight.numel() * self.qweight.element_size())
            + int(self.ue8m0_scale_dict.numel() * self.ue8m0_scale_dict.element_size())
            + int(self.ue8m0_scale_indices.numel() * self.ue8m0_scale_indices.element_size())
            + int(self.ue8m0_scale_escapes.numel() * self.ue8m0_scale_escapes.element_size())
            + int(
                self.ue8m0_scale_escape_offsets.numel()
                * self.ue8m0_scale_escape_offsets.element_size()
            )
        )

    def effective_bpw(self) -> float:
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> QatMxfp4V2GpuWeight:
        return QatMxfp4V2GpuWeight(
            qweight=self.qweight.to(device=device).contiguous(),
            ue8m0_scale_dict=self.ue8m0_scale_dict.to(device=device).contiguous(),
            ue8m0_scale_indices=self.ue8m0_scale_indices.to(device=device).contiguous(),
            ue8m0_scale_escapes=self.ue8m0_scale_escapes.to(device=device).contiguous(),
            ue8m0_scale_escape_offsets=self.ue8m0_scale_escape_offsets.to(
                device=device
            ).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
        )

    @classmethod
    def from_pack(cls, pack: Any, *, device: Any = "cpu") -> QatMxfp4V2GpuWeight:
        """Zero-loss materialization from ``bitloom_core.format_v2.QatMxfp4V2MatrixPack``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        rows, cols = int(pack.rows), int(pack.cols)
        if rows == 0 or cols == 0:
            qw_t = torch.empty((rows, 0), dtype=torch.uint32, device=device)
            idx_t = torch.empty((rows, 0), dtype=torch.uint8, device=device)
        else:
            qw_np = (
                np.frombuffer(pack.qweight, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, cols // 8)
            )
            idx_np = (
                np.frombuffer(pack.ue8m0_scale_indices, dtype=np.uint8)
                .copy()
                .reshape(rows, pack.scale_index_bytes_per_row)
            )
            qw_t = torch.from_numpy(qw_np).to(device=device).contiguous()
            idx_t = torch.from_numpy(idx_np).to(device=device).contiguous()

        dict_t = (
            torch.from_numpy(np.frombuffer(pack.ue8m0_scale_dict, dtype=np.uint8).copy())
            .to(device=device)
            .contiguous()
        )
        esc_t = (
            torch.from_numpy(np.frombuffer(pack.ue8m0_scale_escapes, dtype=np.uint8).copy())
            .to(device=device)
            .contiguous()
        )
        off_np = np.asarray(pack.ue8m0_scale_escape_offsets, dtype=np.uint32)
        off_t = torch.from_numpy(off_np).to(device=device).contiguous()
        return cls(
            qweight=qw_t,
            ue8m0_scale_dict=dict_t,
            ue8m0_scale_indices=idx_t,
            ue8m0_scale_escapes=esc_t,
            ue8m0_scale_escape_offsets=off_t,
            out_features=rows,
            in_features=cols,
        )


def pack_qat_mxfp4_v2_from_v1(
    v1_weight: QatMxfp4GpuWeight,
    *,
    device: Any | None = None,
) -> QatMxfp4V2GpuWeight:
    """Convert a v1 ``QatMxfp4GpuWeight`` into a 0-ULP ``QatMxfp4V2GpuWeight``."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    target_dev = device if device is not None else v1_weight.qweight.device
    rows, cols = v1_weight.out_features, v1_weight.in_features
    if rows == 0 or cols == 0:
        return QatMxfp4V2GpuWeight(
            qweight=v1_weight.qweight.to(device=target_dev).contiguous(),
            ue8m0_scale_dict=torch.arange(7, dtype=torch.uint8, device=target_dev),
            ue8m0_scale_indices=torch.empty((rows, 0), dtype=torch.uint8, device=target_dev),
            ue8m0_scale_escapes=torch.empty((0,), dtype=torch.uint8, device=target_dev),
            ue8m0_scale_escape_offsets=torch.empty((0,), dtype=torch.uint32, device=target_dev),
            out_features=rows,
            in_features=cols,
        )

    sc_np = v1_weight.ue8m0_scales.detach().to("cpu", dtype=torch.uint8).numpy()
    num_groups = sc_np.shape[1]
    cnt = np.bincount(sc_np.reshape(-1), minlength=256)
    dict_np = np.lexsort((np.arange(256), -cnt))[:7].astype(np.uint8)
    inv = np.full(256, 7, dtype=np.uint8)
    inv[dict_np] = np.arange(7, dtype=np.uint8)
    codes = inv[sc_np]  # [N, G] in 0..7

    row_idx_bytes = (num_groups * 3 + 7) // 8
    pad_g = ((num_groups + 7) // 8) * 8
    if pad_g != num_groups:
        c_pad = np.zeros((rows, pad_g), dtype=np.uint64)
        c_pad[:, :num_groups] = codes
    else:
        c_pad = codes.astype(np.uint64)
    sh8 = (np.arange(8, dtype=np.uint64) * 3).reshape(1, 1, 8)
    packed_u32 = np.bitwise_or.reduce(c_pad.reshape(rows, -1, 8) << sh8, axis=-1).astype(np.uint32)
    idx_np = (
        packed_u32.view(np.uint8)
        .reshape(rows, -1, 4)[:, :, :3]
        .reshape(rows, -1)[:, :row_idx_bytes]
    )

    is_esc = codes == 7
    esc_counts = is_esc.sum(axis=1, dtype=np.uint32)
    total_esc = int(esc_counts.sum())
    if total_esc == 0:
        esc_np = np.empty((0,), dtype=np.uint8)
        off_np = np.empty((0,), dtype=np.uint32)
    else:
        esc_np = sc_np[is_esc].astype(np.uint8, copy=True)
        off_np = np.empty((rows + 1,), dtype=np.uint32)
        off_np[0] = 0
        np.cumsum(esc_counts, out=off_np[1:])

    return QatMxfp4V2GpuWeight(
        qweight=v1_weight.qweight.to(device=target_dev).contiguous(),
        ue8m0_scale_dict=torch.from_numpy(dict_np.copy()).to(device=target_dev).contiguous(),
        ue8m0_scale_indices=torch.from_numpy(idx_np.copy()).to(device=target_dev).contiguous(),
        ue8m0_scale_escapes=torch.from_numpy(esc_np).to(device=target_dev).contiguous(),
        ue8m0_scale_escape_offsets=torch.from_numpy(off_np).to(device=target_dev).contiguous(),
        out_features=rows,
        in_features=cols,
    )


def qat_mxfp4_v2_gemm(
    x: torch.Tensor,
    weight: QatMxfp4V2GpuWeight,
) -> torch.Tensor:
    """Execute 0-ULP Format v2 ``qat_mxfp4_v2`` GEMM (Top-7 UE8M0 fast path + escape fallback)."""
    import torch  # noqa: PLC0415

    load_qat_mxfp4_extension()
    return torch.ops.bitloom.qat_mxfp4_v2_gemm(
        x,
        weight.qweight,
        weight.ue8m0_scale_dict,
        weight.ue8m0_scale_indices,
        weight.ue8m0_scale_escapes,
        weight.ue8m0_scale_escape_offsets,
    )
