#!/usr/bin/env python3
"""Gate 2 CUDA Microkernel Harness, 5-SM `ptxas` Audit & SM86 Benchmark for `lut4_shared11`.

Standalone Gate 2 module for the fixed-width MoE Silver primitive
(`64-Profile Shared-Selector E4M3 LUT4`, `4.34375 bpw`, `556 B / N16xK64` tile):
  1. Pure-NumPy CPU pre-swizzle codec (`q_nib` 512 B + `q_sel` 44 B = 11x uint32 + `row_scale`),
     0-ULP FP8/BF16 unpacker, exact byte ledger, and zero-unpack EP/TP slicing.
  2. Standalone JIT loader for `packages/kernels/csrc/lut4_silver/` (zero changes to production
     `packages/kernels/src/` or Format `"0.2"`/`"0.3"` ABI).
  3. 5-SM `ptxas -v` register, stack-frame, and spill audit (`sm_80..sm_120`).
  4. SM86 SMEM bank-conflict & decode-path A/B (`4 KiB` 4x BF16 SMEM vs `1 KiB` compact SMEM
     vs `__ldg` L1 cache vs `4 KiB` 8x E4M3 SMEM + `mad.lo.u32`).
  5. L2-flushed median-of-50 SM86 head-to-head Grouped MoE benchmark vs `lut5_sel` Gold MoE
     and legacy `escape_int7_v2` Silver (`~4.40 bpw`).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _src = str(REPO_ROOT / "packages" / _pkg / "src")
    if _src not in sys.path and Path(_src).is_dir():
        sys.path.insert(0, _src)

from bitloom_kernels.jit import KernelExtensionSpec, csrc_dir_for  # noqa: E402

import bench.bench_lut4_shared_silver_gate1 as g1_l4  # noqa: E402
import bench.bench_lut5_sel_gate1 as g1_l5  # noqa: E402
from bench.bench_lut5_sel_gate2_cuda import (  # noqa: E402
    DEFAULT_5SM_ARCHS,
    _query_gpu_telemetry,
    _sample_escape_matrix_realistic,
    _time_cuda_op_us,
    estimate_register_occupancy,
    parse_ptxas_stderr,
)

if TYPE_CHECKING:
    import torch

LUT4_SILVER_EXTENSION_SPEC = KernelExtensionSpec(
    name="lut4_silver",
    csrc_subdir="lut4_silver",
    source_files=("bindings.cpp", "lut4_silver_cuda.cu"),
    required_files=(
        "bindings.cpp",
        "lut4_silver_cuda.cu",
        "_lut4_silver_primitives.cuh",
        "lut4_silver_moe_kernels.cuh",
    ),
    op_names=(
        "lut4_silver_pack",
        "lut4_silver_dequant_fp8",
        "lut4_silver_dequant_bf16",
        "lut4_silver_moe_build_groups",
        "lut4_silver_moe_gemm",
        "lut4_silver_moe_afp8_gemm",
    ),
    min_runtime_sm=80,
)

_LOADED_LUT4_SO_PATH: Path | None = None

# Pre-swizzle lane-to-column mapping within a 32-column half for t in 0..3:
#   t=0,1 -> Group A = K[0:8] + K[16:24]
#   t=2,3 -> Group B = K[8:16] + K[24:32]
_HALF_COL_MAP = np.array(
    [
        [4 * t + 0, 4 * t + 1, 4 * t + 2, 4 * t + 3, 16 + 4 * t, 17 + 4 * t, 18 + 4 * t, 19 + 4 * t]
        for t in range(4)
    ],
    dtype=np.int64,
)
_NIB_SHIFTS = np.arange(8, dtype=np.uint32) * np.uint32(4)


def csrc_lut4_silver_dir() -> Path:
    """Return the directory containing `lut4_silver` CUDA/C++ extension sources."""
    return csrc_dir_for("lut4_silver")


# ---------------------------------------------------------------------------
# 1. Pure-NumPy CPU Pre-Swizzle Codec (556 B / N16xK64, Zero K=704 Pad)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lut4SilverPack:
    """Pre-swizzled NumPy layout of 2D `[N, K]` or 3D `[E, N, K]` `lut4_shared11` weights."""

    q_nib: np.ndarray  # uint32 [..., num_n16, num_k64, 32, 4]  (512 B / tile)
    q_sel: np.ndarray  # uint32 [..., num_n16, num_k64, 11]     ( 44 B / tile)
    row_scale: np.ndarray  # float32 [..., N]
    out_features: int
    in_features: int
    num_experts: int | None = None

    @property
    def nbytes(self) -> int:
        return int(self.q_nib.nbytes) + int(self.q_sel.nbytes) + int(self.row_scale.nbytes)

    @property
    def bpw(self) -> float:
        elems = (self.num_experts or 1) * self.out_features * self.in_features
        return (self.nbytes * 8.0) / float(elems) if elems > 0 else 0.0


def pack_lut4_silver_numpy(
    nibbles: np.ndarray,
    selectors: np.ndarray,
    row_scale: np.ndarray,
) -> Lut4SilverPack:
    """Pack logical `(nibbles [..., N, K], selectors [..., N, num_k32, 2], row_scale [..., N])`.

    Enforces `lut4_shared11` parity (`(u_A & 1) == (u_B & 1)`) and produces exact
    `556 B / N16xK64` pre-swizzled streams (`q_nib` 512 B + `q_sel` 44 B = `11 x uint32`).
    """
    nib = np.asarray(nibbles, dtype=np.uint8)
    sel = np.asarray(selectors, dtype=np.uint8)
    rs = np.asarray(row_scale, dtype=np.float32)

    if nib.ndim not in (2, 3):
        raise ValueError(f"nibbles must be 2D or 3D, got shape {nib.shape}")
    is_3d = nib.ndim == 3
    if not is_3d:
        nib = nib[None, :, :]
        sel = sel[None, :, :, :]
        rs_b = rs[None, :]
    else:
        rs_b = rs

    b_sz, n_rows, k_cols = nib.shape
    num_k32 = (k_cols + 31) // 32
    if sel.shape != (b_sz, n_rows, num_k32, 2):
        raise ValueError(f"selectors shape {sel.shape} != expected {(b_sz, n_rows, num_k32, 2)}")
    if rs_b.shape != (b_sz, n_rows):
        raise ValueError(f"row_scale shape {rs.shape} incompatible with {(b_sz, n_rows)}")
    if not np.array_equal(sel[..., 0] & np.uint8(1), sel[..., 1] & np.uint8(1)):
        raise ValueError("lut4_shared11 requires (u_A & 1) == (u_B & 1) for every K32 block")

    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    k32_pad = num_k64 * 2

    nib_p = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sel_p = np.zeros((b_sz, n_pad, k32_pad, 2), dtype=np.uint8)
    nib_p[:, :n_rows, :k_cols] = nib & np.uint8(0x0F)
    sel_p[:, :n_rows, :num_k32, :] = sel & np.uint8(0x3F)

    # Pack q_nib: [B, num_n16, num_k64, 32, 4] uint32
    n_t = nib_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    n_g = np.take(n_t, _HALF_COL_MAP, axis=-1)
    n_g = np.transpose(n_g, (0, 1, 4, 3, 6, 5, 2, 7)).astype(np.uint32)
    n_words = np.sum(n_g << _NIB_SHIFTS, axis=-1, dtype=np.uint32)
    q_nib = np.ascontiguousarray(n_words.reshape(b_sz, num_n16, num_k64, 32, 4))

    # Pack q_sel: [B, num_n16, num_k64, 11] uint32
    # Reshape selectors -> [B, num_n16, 2(hr), 8(g), num_k64, 2(hk), 2(A/B)]
    s_t = sel_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 2).astype(np.uint32)
    s_t = np.transpose(s_t, (0, 1, 4, 3, 5, 2, 6))  # [B, N16, K64, 8(g), 2(hk), 2(hr), 2(A/B)]
    ua = s_t[..., 0]  # [B, N16, K64, 8, 2, 2]
    ub = s_t[..., 1]
    a5 = ua >> np.uint32(1)
    b5 = ub >> np.uint32(1)
    h1 = ua & np.uint32(1)

    # Order of 4 items per g: (hk=0,hr=0)=0a, (hk=0,hr=1)=1a, (hk=1,hr=0)=0b, (hk=1,hr=1)=1b
    a20 = (
        a5[..., 0, 0]
        | (a5[..., 0, 1] << np.uint32(5))
        | (a5[..., 1, 0] << np.uint32(10))
        | (a5[..., 1, 1] << np.uint32(15))
    )
    b20 = (
        b5[..., 0, 0]
        | (b5[..., 0, 1] << np.uint32(5))
        | (b5[..., 1, 0] << np.uint32(10))
        | (b5[..., 1, 1] << np.uint32(15))
    )
    h4 = (
        h1[..., 0, 0]
        | (h1[..., 0, 1] << np.uint32(1))
        | (h1[..., 1, 0] << np.uint32(2))
        | (h1[..., 1, 1] << np.uint32(3))
    )

    p32 = (a20 | ((b20 & np.uint32(0xFFF)) << np.uint32(20))).astype(np.uint32)  # [..., 8]
    p8 = ((b20 >> np.uint32(12)) & np.uint32(0xFF)).astype(np.uint32)  # [..., 8]

    q_sel = np.zeros((b_sz, num_n16, num_k64, 11), dtype=np.uint32)
    q_sel[..., 0:8] = p32
    q_sel[..., 8] = (
        p8[..., 0]
        | (p8[..., 1] << np.uint32(8))
        | (p8[..., 2] << np.uint32(16))
        | (p8[..., 3] << np.uint32(24))
    )
    q_sel[..., 9] = (
        p8[..., 4]
        | (p8[..., 5] << np.uint32(8))
        | (p8[..., 6] << np.uint32(16))
        | (p8[..., 7] << np.uint32(24))
    )
    h_word = np.zeros((b_sz, num_n16, num_k64), dtype=np.uint32)
    for g_idx in range(8):
        h_word |= h4[..., g_idx] << np.uint32(g_idx * 4)
    q_sel[..., 10] = h_word

    if not is_3d:
        q_nib = q_nib[0]
        q_sel = q_sel[0]

    return Lut4SilverPack(
        q_nib=q_nib,
        q_sel=np.ascontiguousarray(q_sel),
        row_scale=np.ascontiguousarray(rs),
        out_features=int(n_rows),
        in_features=int(k_cols),
        num_experts=int(b_sz) if is_3d else None,
    )


def unpack_lut4_silver_fp8_numpy(pack: Lut4SilverPack) -> np.ndarray:
    """Decode pre-swizzled `Lut4SilverPack` back to exact `[..., N, K]` uint8 FP8 E4M3 bytes."""
    v_u8 = g1_l4.parse_lut4_e4m3_bytes()
    is_3d = pack.num_experts is not None
    q_nib = pack.q_nib if is_3d else pack.q_nib[None, ...]
    q_sel = pack.q_sel if is_3d else pack.q_sel[None, ...]

    b_sz, num_n16, num_k64, _, _ = q_nib.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64

    # Unpack q_sel -> u_A, u_B of shape [B, N16, K64, 8(g), 2(hk), 2(hr)]
    p32 = q_sel[..., 0:8]
    p8_lo = q_sel[..., 8]
    p8_hi = q_sel[..., 9]
    hw = q_sel[..., 10]

    p8 = np.empty((b_sz, num_n16, num_k64, 8), dtype=np.uint32)
    for g_idx in range(4):
        p8[..., g_idx] = (p8_lo >> np.uint32(g_idx * 8)) & np.uint32(0xFF)
        p8[..., 4 + g_idx] = (p8_hi >> np.uint32(g_idx * 8)) & np.uint32(0xFF)
    h4 = np.empty((b_sz, num_n16, num_k64, 8), dtype=np.uint32)
    for g_idx in range(8):
        h4[..., g_idx] = (hw >> np.uint32(g_idx * 4)) & np.uint32(0xF)

    b20 = (p32 >> np.uint32(20)) | (p8 << np.uint32(12))

    # Build selector per lane [B, N16, K64, 8(g), 4(t), 4(slot)]
    u_lane = np.empty((b_sz, num_n16, num_k64, 8, 4, 4), dtype=np.uint32)
    for t_idx in range(4):
        ab20 = p32 if t_idx < 2 else b20
        u_lane[..., t_idx, 0] = ((ab20 << np.uint32(1)) & np.uint32(0x3E)) | (h4 & np.uint32(1))
        u_lane[..., t_idx, 1] = ((ab20 >> np.uint32(4)) & np.uint32(0x3E)) | (
            (h4 >> np.uint32(1)) & np.uint32(1)
        )
        u_lane[..., t_idx, 2] = ((ab20 >> np.uint32(9)) & np.uint32(0x3E)) | (
            (h4 >> np.uint32(2)) & np.uint32(1)
        )
        u_lane[..., t_idx, 3] = ((ab20 >> np.uint32(14)) & np.uint32(0x3E)) | (
            (h4 >> np.uint32(3)) & np.uint32(1)
        )

    # Unpack 8 nibbles per uint32: [B, N16, K64, 8(g), 4(t), 4(slot), 8(nib)]
    words = q_nib.reshape(b_sz, num_n16, num_k64, 8, 4, 4)
    nibs = ((words[..., None] >> _NIB_SHIFTS) & np.uint32(0xF)).astype(np.uint8)
    mag = (nibs & np.uint8(0x7)).astype(np.int64)
    sgn = ((nibs & np.uint8(0x8)) << np.uint8(4)).astype(np.uint8)
    u_exp = np.broadcast_to(u_lane[..., None], mag.shape).astype(np.int64)
    fp8_swz = (v_u8[u_exp, mag] | sgn).reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2, 8)

    # Invert transpose + _HALF_COL_MAP scatter -> [B, N16, 2(hr), 8(g), K64, 2(hk), 32]
    fp8_tr = np.transpose(fp8_swz, (0, 1, 6, 3, 2, 5, 4, 7))
    out = np.empty((b_sz, num_n16, 2, 8, num_k64, 2, 32), dtype=np.uint8)
    for t_idx in range(4):
        out[..., _HALF_COL_MAP[t_idx]] = fp8_tr[..., t_idx, :]
    out = out.reshape(b_sz, n_pad, k_pad)[:, : pack.out_features, : pack.in_features]
    return out if is_3d else out[0]


def unpack_lut4_silver_f32_numpy(
    pack: Lut4SilverPack, *, apply_row_scale: bool = True
) -> np.ndarray:
    """Decode pre-swizzled `Lut4SilverPack` back to exact float32 weights."""
    fp8 = unpack_lut4_silver_fp8_numpy(pack)
    f32 = g1_l5.decode_e4m3fn_u8_to_f32(fp8)
    if apply_row_scale:
        f32 = f32 * pack.row_scale[..., None]
    return f32.astype(np.float32)


def slice_lut4_silver_experts_numpy(pack: Lut4SilverPack, start: int, end: int) -> Lut4SilverPack:
    """Zero-unpack EP slicing along expert dimension `[start:end]`."""
    if pack.num_experts is None:
        raise ValueError("EP slicing requires a 3D MoE Lut4SilverPack")
    return Lut4SilverPack(
        q_nib=np.ascontiguousarray(pack.q_nib[start:end]),
        q_sel=np.ascontiguousarray(pack.q_sel[start:end]),
        row_scale=np.ascontiguousarray(pack.row_scale[start:end]),
        out_features=pack.out_features,
        in_features=pack.in_features,
        num_experts=int(end - start),
    )


def slice_lut4_silver_n_numpy(pack: Lut4SilverPack, n_start: int, n_end: int) -> Lut4SilverPack:
    """Zero-unpack TP slicing along N16-aligned output rows `[n_start:n_end]`."""
    if (n_start % 16) != 0 or (n_end % 16) != 0:
        raise ValueError(f"N16-aligned slicing required, got [{n_start}:{n_end}]")
    nb0, nb1 = n_start // 16, n_end // 16
    if pack.num_experts is None:
        return Lut4SilverPack(
            q_nib=np.ascontiguousarray(pack.q_nib[nb0:nb1]),
            q_sel=np.ascontiguousarray(pack.q_sel[nb0:nb1]),
            row_scale=np.ascontiguousarray(pack.row_scale[n_start:n_end]),
            out_features=int(n_end - n_start),
            in_features=pack.in_features,
            num_experts=None,
        )
    return Lut4SilverPack(
        q_nib=np.ascontiguousarray(pack.q_nib[:, nb0:nb1]),
        q_sel=np.ascontiguousarray(pack.q_sel[:, nb0:nb1]),
        row_scale=np.ascontiguousarray(pack.row_scale[:, n_start:n_end]),
        out_features=int(n_end - n_start),
        in_features=pack.in_features,
        num_experts=pack.num_experts,
    )


# ---------------------------------------------------------------------------
# 2. Standalone GPU Extension Loader & Lightweight Python Wrappers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lut4SilverCudaWeight:
    """Device-resident pre-swizzled `lut4_shared11` MoE weights (`556 B / N16xK64`)."""

    q_nib: Any  # torch.Tensor uint32 [E, num_n16, num_k64, 32, 4]
    q_sel: Any  # torch.Tensor uint32 [E, num_n16, num_k64, 11]
    row_scale: Any  # torch.Tensor float32 [E, N]
    out_features: int
    in_features: int
    num_experts: int | None = None

    @property
    def nbytes(self) -> int:
        return (
            int(self.q_nib.numel() * self.q_nib.element_size())
            + int(self.q_sel.numel() * self.q_sel.element_size())
            + int(self.row_scale.numel() * self.row_scale.element_size())
        )

    @property
    def bpw(self) -> float:
        elems = (self.num_experts or 1) * self.out_features * self.in_features
        return (self.nbytes * 8.0) / float(elems) if elems > 0 else 0.0


def load_lut4_silver_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Compile and load standalone `bitloom::lut4_silver_*` CUDA extension."""
    global _LOADED_LUT4_SO_PATH
    if _LOADED_LUT4_SO_PATH is not None and not force_rebuild:
        return _LOADED_LUT4_SO_PATH

    from bitloom_kernels.jit import compile_kernel_extension  # noqa: PLC0415

    so_path = compile_kernel_extension(
        LUT4_SILVER_EXTENSION_SPEC,
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_LUT4_SO_PATH = so_path
    return so_path


def pack_lut4_silver_cuda_weights(
    nibbles: np.ndarray | torch.Tensor,
    selectors: np.ndarray | torch.Tensor,
    row_scale: np.ndarray | torch.Tensor,
    *,
    device: Any = "cuda:0",
) -> Lut4SilverCudaWeight:
    """Pack `[N, K]` or `[E, N, K]` `lut4_shared11` tensors onto GPU via CUDA pre-swizzle."""
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    nib_t = (
        nibbles.to(device=device, dtype=torch.uint8)
        if isinstance(nibbles, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(nibbles, dtype=np.uint8)).to(device)
    )
    sel_t = (
        selectors.to(device=device, dtype=torch.uint8)
        if isinstance(selectors, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(selectors, dtype=np.uint8)).to(device)
    )
    rs_t = (
        row_scale.to(device=device, dtype=torch.float32)
        if isinstance(row_scale, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(row_scale, dtype=np.float32)).to(device)
    )
    q_nib, q_sel = torch.ops.bitloom.lut4_silver_pack(nib_t, sel_t)
    is_3d = nib_t.dim() == 3
    return Lut4SilverCudaWeight(
        q_nib=q_nib,
        q_sel=q_sel,
        row_scale=rs_t.contiguous(),
        out_features=int(nib_t.size(-2)),
        in_features=int(nib_t.size(-1)),
        num_experts=int(nib_t.size(0)) if is_3d else None,
    )


def lut4_silver_dequant_fp8(w: Lut4SilverCudaWeight) -> torch.Tensor:
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    return torch.ops.bitloom.lut4_silver_dequant_fp8(
        w.q_nib, w.q_sel, int(w.out_features), int(w.in_features)
    )


def lut4_silver_dequant_bf16(
    w: Lut4SilverCudaWeight, *, apply_row_scale: bool = True
) -> torch.Tensor:
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    rs = w.row_scale if apply_row_scale else None
    return torch.ops.bitloom.lut4_silver_dequant_bf16(
        w.q_nib, w.q_sel, rs, int(w.out_features), int(w.in_features)
    )


def lut4_silver_moe_build_groups(
    slot_ids: torch.Tensor,
    num_experts: int,
    num_tokens: int,
    *,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    res = torch.ops.bitloom.lut4_silver_moe_build_groups(
        slot_ids, token_indices, int(num_experts), int(num_tokens), int(top_k)
    )
    return (res[0], res[1], res[2], res[3], res[4])


def lut4_silver_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    w: Lut4SilverCudaWeight,
    *,
    top_k: int = 1,
    token_indices: torch.Tensor | None = None,
    prebuilt_groups: Sequence[torch.Tensor] | None = None,
    skip_invalid_zero: bool = False,
    geom_override: int = 0,
    lut_mode: int = 1,
) -> torch.Tensor:
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    ae, go, sp, st, mc = (
        (
            prebuilt_groups[0],
            prebuilt_groups[1],
            prebuilt_groups[2],
            prebuilt_groups[3],
            prebuilt_groups[4],
        )
        if prebuilt_groups is not None
        else (None, None, None, None, None)
    )
    return torch.ops.bitloom.lut4_silver_moe_gemm(
        x,
        slot_ids,
        w.q_nib,
        w.q_sel,
        w.row_scale,
        int(top_k),
        token_indices,
        ae,
        go,
        sp,
        st,
        mc,
        bool(skip_invalid_zero),
        int(geom_override),
        int(lut_mode),
    )


def lut4_silver_moe_afp8_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    w: Lut4SilverCudaWeight,
    *,
    x_scale: torch.Tensor | None = None,
    top_k: int = 1,
    token_indices: torch.Tensor | None = None,
    prebuilt_groups: Sequence[torch.Tensor] | None = None,
    skip_invalid_zero: bool = False,
    geom_override: int = 0,
    lut_mode: int = 0,
) -> torch.Tensor:
    import torch  # noqa: PLC0415

    load_lut4_silver_extension()
    ae, go, sp, st, mc = (
        (
            prebuilt_groups[0],
            prebuilt_groups[1],
            prebuilt_groups[2],
            prebuilt_groups[3],
            prebuilt_groups[4],
        )
        if prebuilt_groups is not None
        else (None, None, None, None, None)
    )
    return torch.ops.bitloom.lut4_silver_moe_afp8_gemm(
        x,
        slot_ids,
        w.q_nib,
        w.q_sel,
        w.row_scale,
        x_scale,
        int(top_k),
        token_indices,
        ae,
        go,
        sp,
        st,
        mc,
        bool(skip_invalid_zero),
        int(geom_override),
        int(lut_mode),
    )


# ---------------------------------------------------------------------------
# 3. 5-SM `ptxas -v` Zero-Spill & Register Occupancy Audit
# ---------------------------------------------------------------------------

_RE_LUT4_MOE_TMPL = re.compile(
    r"lut4_silver_moe_(afp8_)?grouped_tc_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE"
)


def evaluate_lut4_ptxas_records(
    records: list[dict[str, Any]],
    *,
    arch: str,
    sm120_moe_reg_limit: int = 96,
) -> dict[str, Any]:
    """Evaluate `ptxas -v` records for `lut4_silver_cuda.cu` on one SM target."""
    entries = [r for r in records if r["kind"] == "entry"]
    helpers = [r for r in records if r["kind"] == "helper"]
    all_checked = [*entries, *helpers]

    tot_stack = sum(r["stack_bytes"] for r in all_checked)
    tot_spill_st = sum(r["spill_stores"] for r in all_checked)
    tot_spill_ld = sum(r["spill_loads"] for r in all_checked)

    min_regs = min((r["registers"] for r in entries), default=0)
    max_regs = max((r["registers"] for r in entries), default=0)
    max_helper_regs = max((r["registers"] for r in helpers), default=0)
    max_smem = max((r["smem_bytes"] for r in all_checked), default=0)

    bf16_by_mt_mode: dict[str, int] = {}
    afp8_by_mt_mode: dict[str, int] = {}
    bf16_mt12_all: list[int] = []
    bf16_mt12_mode0: list[int] = []
    afp8_mt12_all: list[int] = []
    afp8_mt12_mode0: list[int] = []

    for r in entries:
        m = _RE_LUT4_MOE_TMPL.search(r["symbol"])
        if not m:
            continue
        is_afp8 = m.group(1) is not None
        mt = int(m.group(4))
        lmode = int(m.group(6))
        key = f"MT{mt}_mode{lmode}"
        bucket = afp8_by_mt_mode if is_afp8 else bf16_by_mt_mode
        bucket[key] = max(bucket.get(key, 0), int(r["registers"]))
        if mt in (1, 2):
            if is_afp8:
                afp8_mt12_all.append(int(r["registers"]))
                if lmode == 0:
                    afp8_mt12_mode0.append(int(r["registers"]))
            else:
                bf16_mt12_all.append(int(r["registers"]))
                if lmode == 0:
                    bf16_mt12_mode0.append(int(r["registers"]))

    bf16_mt12_max = max(bf16_mt12_all, default=0)
    bf16_mt12_m0_max = max(bf16_mt12_mode0, default=0)
    afp8_mt12_max = max(afp8_mt12_all, default=0)
    afp8_mt12_m0_max = max(afp8_mt12_mode0, default=0)

    bf16_ctas, bf16_occ = estimate_register_occupancy(
        bf16_mt12_m0_max or bf16_mt12_max, arch=arch, threads_per_block=128
    )
    afp8_ctas, afp8_occ = estimate_register_occupancy(
        afp8_mt12_m0_max or afp8_mt12_max, arch=arch, threads_per_block=128
    )

    failures: list[str] = []
    if not entries:
        failures.append("zero entry kernels compiled")
    for r in all_checked:
        if r["stack_bytes"] > 0 or r["spill_stores"] > 0 or r["spill_loads"] > 0:
            failures.append(
                f"{r['kind']} {r['symbol']} stack={r['stack_bytes']}B "
                f"spill={r['spill_stores']}B/{r['spill_loads']}B"
            )
    if arch == "sm_120" and bf16_mt12_m0_max > sm120_moe_reg_limit:
        failures.append(
            f"sm_120 BF16 MoE MT1/MT2 mode0 regs={bf16_mt12_m0_max} > {sm120_moe_reg_limit}"
        )
    if arch == "sm_120" and afp8_mt12_m0_max > sm120_moe_reg_limit:
        failures.append(
            f"sm_120 A-FP8 MoE MT1/MT2 mode0 regs={afp8_mt12_m0_max} > {sm120_moe_reg_limit}"
        )

    return {
        "arch": arch,
        "num_entries": len(entries),
        "num_helpers": len(helpers),
        "min_regs": min_regs,
        "max_regs": max_regs,
        "max_helper_regs": max_helper_regs,
        "max_static_smem_bytes": max_smem,
        "bf16_mt12_mode0_max_regs": bf16_mt12_m0_max,
        "bf16_mt12_all_max_regs": bf16_mt12_max,
        "bf16_mt12_ctas_per_sm": bf16_ctas,
        "bf16_mt12_occupancy_pct": bf16_occ,
        "afp8_mt12_mode0_max_regs": afp8_mt12_m0_max,
        "afp8_mt12_all_max_regs": afp8_mt12_max,
        "afp8_mt12_ctas_per_sm": afp8_ctas,
        "afp8_mt12_occupancy_pct": afp8_occ,
        "bf16_by_mt_mode": dict(sorted(bf16_by_mt_mode.items())),
        "afp8_by_mt_mode": dict(sorted(afp8_by_mt_mode.items())),
        "stack_bytes": tot_stack,
        "spill_stores": tot_spill_st,
        "spill_loads": tot_spill_ld,
        "zero_spill": (tot_stack == 0 and tot_spill_st == 0 and tot_spill_ld == 0),
        "passed": len(failures) == 0,
        "failures": failures,
    }


def run_5sm_ptxas_audit(
    archs: list[str] | None = None,
    *,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    """Compile `lut4_silver_cuda.cu` across all 5 SMs with `ptxas -v` and verify 0B spill/stack."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.jit import (  # noqa: PLC0415
        collect_cuda_include_paths,
        detect_nvidia_cuda_home,
    )
    from torch.utils.cpp_extension import include_paths  # noqa: PLC0415

    eff_archs = list(archs) if archs else list(DEFAULT_5SM_ARCHS)
    cuda_home = detect_nvidia_cuda_home(torch.version.cuda)
    if cuda_home is None or not (cuda_home / "bin" / "nvcc").is_file():
        raise RuntimeError("Could not locate CUDA 12.8+/13.x nvcc for 5-SM ptxas audit")
    nvcc = str(cuda_home / "bin" / "nvcc")

    nvcc_ver_out = subprocess.check_output([nvcc, "--version"], text=True)
    m_ver = re.search(r"release\s+([\d.]+)", nvcc_ver_out)
    cuda_release = m_ver.group(1) if m_ver else str(torch.version.cuda)

    inc_flags = [f"-I{p}" for p in include_paths(device_type="cuda")]
    inc_flags.extend(f"-I{p}" for p in collect_cuda_include_paths(cuda_home))
    py_inc = sysconfig.get_path("include")
    if py_inc:
        inc_flags.append(f"-I{py_inc}")

    cu_path = (csrc_lut4_silver_dir() / "lut4_silver_cuda.cu").resolve()
    audit: dict[str, Any] = {
        "nvcc_release": cuda_release,
        "archs": eff_archs,
        "results": {},
        "passed": True,
        "failures": [],
    }

    with tempfile.TemporaryDirectory() as tmpdir:

        def _compile_one(arch: str) -> tuple[str, dict[str, Any]]:
            out_cubin = str(Path(tmpdir) / f"lut4_silver_{arch}.cubin")
            cmd = [
                nvcc,
                "--cubin",
                str(cu_path),
                "-o",
                out_cubin,
                "-O3",
                "-std=c++20",
                f"-arch={arch}",
                "--expt-relaxed-constexpr",
                "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                "--ptxas-options=-v",
                f"-I{cu_path.parent}",
                *inc_flags,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"nvcc failed for lut4_silver ({arch}):\n{proc.stderr[-2000:]}")
            recs = parse_ptxas_stderr(proc.stderr)
            return arch, evaluate_lut4_ptxas_records(recs, arch=arch)

        with ThreadPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as pool:
            for arch, res in pool.map(_compile_one, eff_archs):
                audit["results"][arch] = res
                if not res["passed"]:
                    audit["passed"] = False
                    for msg in res["failures"]:
                        audit["failures"].append(f"{arch}: {msg}")

    if fail_on_error and not audit["passed"]:
        raise RuntimeError(f"5-SM ptxas audit FAILED: {'; '.join(audit['failures'])}")
    return audit


# ---------------------------------------------------------------------------
# 4. Random Valid `lut4_shared11` Generators & Route Helpers
# ---------------------------------------------------------------------------


def make_random_shared11_tensors(
    shape_prefix: tuple[int, ...],
    n_rows: int,
    k_cols: int,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate valid `(nibbles, selectors, row_scales)` obeying `u_A % 2 == u_B % 2`."""
    rng = np.random.default_rng(seed)
    num_k32 = (k_cols + 31) // 32
    nib = rng.integers(0, 16, size=(*shape_prefix, n_rows, k_cols), dtype=np.uint8)
    h = rng.integers(0, 2, size=(*shape_prefix, n_rows, num_k32, 1), dtype=np.uint8)
    ab = rng.integers(0, 32, size=(*shape_prefix, n_rows, num_k32, 2), dtype=np.uint8)
    sel = ((ab << np.uint8(1)) | h).astype(np.uint8)
    rs = rng.uniform(0.01, 0.2, size=(*shape_prefix, n_rows)).astype(np.float32)
    return nib, sel, rs


def _make_moe_route(
    p_pairs: int,
    num_experts: int,
    *,
    top_k: int = 8,
    skewed: bool,
    seed: int,
    device: Any,
) -> tuple[Any, Any, int]:
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    m_in = max(1, (p_pairs + top_k - 1) // top_k)
    tok = (torch.arange(p_pairs, dtype=torch.int32, device=device) // top_k).clamp_max(m_in - 1)
    if not skewed:
        slots = torch.from_numpy(rng.integers(0, num_experts, size=(p_pairs,), dtype=np.int32)).to(
            device
        )
    else:
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        probs = 1.0 / (ranks**1.05)
        probs /= probs.sum()
        slots = torch.from_numpy(
            rng.choice(num_experts, size=(p_pairs,), p=probs).astype(np.int32)
        ).to(device)
    return slots, tok, m_in


# ---------------------------------------------------------------------------
# 5. Numerical Parity vs Gate 1 Reference & SM86 A/B + Head-to-Head Benchmarks
# ---------------------------------------------------------------------------


def run_numerical_parity_suite(device: Any) -> list[dict[str, Any]]:
    """Verify GPU 0-ULP dequant + BF16 & A-FP8 Grouped MoE parity against Gate 1 reference."""
    import torch  # noqa: PLC0415

    results: list[dict[str, Any]] = []
    shapes = (
        ("K64_unit", 8, 64, 64, 16),
        ("K704_zero_pad", 12, 128, 704, 32),
        ("K1408_tp_slice", 12, 96, 1408, 48),
        ("K2816_w13_full", 8, 128, 2816, 64),
    )

    for idx, (name, num_e, n_rows, k_cols, p_pairs) in enumerate(shapes):
        nib, sel, rs = make_random_shared11_tensors((num_e,), n_rows, k_cols, seed=900 + idx)

        # Gate 1 reference FP32 weight matrix [E, N, K]
        ref_w_list = []
        for e in range(num_e):
            g1_packed = g1_l4.pack_lut4_reference_numpy(nib[e], sel[e], rs[e], mode="lut4_shared11")
            ref_w_list.append(g1_l4.unpack_lut4_reference_numpy(g1_packed))
        ref_w_np = np.stack(ref_w_list, axis=0)

        w_cuda = pack_lut4_silver_cuda_weights(nib, sel, rs, device=device)

        # Verify exact physical bytes vs Gate 1 byte ledger
        ledger = g1_l4.compute_lut4_physical_bytes(n_rows, k_cols, mode="lut4_shared11")
        expected_total_bytes = num_e * ledger["total_bytes"]
        assert w_cuda.nbytes == expected_total_bytes, (
            f"{name}: bytes {w_cuda.nbytes} != Gate1 {expected_total_bytes}"
        )

        # Verify 0-ULP FP8 and BF16 dequantization
        cpu_pack = pack_lut4_silver_numpy(nib, sel, rs)
        cpu_fp8 = unpack_lut4_silver_fp8_numpy(cpu_pack)
        gpu_fp8 = lut4_silver_dequant_fp8(w_cuda).cpu().numpy()
        assert np.array_equal(gpu_fp8, cpu_fp8), f"{name}: GPU FP8 dequant != CPU reference"

        cpu_bf16_u16 = g1_l5.e4m3_normal_u8_to_bf16_u16(cpu_fp8)
        gpu_bf16_u16 = (
            lut4_silver_dequant_bf16(w_cuda, apply_row_scale=False).view(torch.uint16).cpu().numpy()
        )
        assert np.array_equal(gpu_bf16_u16, cpu_bf16_u16), (
            f"{name}: GPU BF16 dequant != 0-ULP reference"
        )

        # Grouped MoE forward parity (all 4 BF16 modes + all 3 A-FP8 modes)
        slots, tok, m_in = _make_moe_route(
            p_pairs, num_e, top_k=4, skewed=False, seed=950 + idx, device=device
        )
        x = torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5
        pg = lut4_silver_moe_build_groups(slots, num_e, m_in, token_indices=tok)

        ref_w_t = torch.from_numpy(ref_w_np).to(device=device, dtype=torch.float32)
        x_f32 = x.float()
        y_ref = torch.empty((p_pairs, n_rows), dtype=torch.float32, device=device)
        for p in range(p_pairs):
            e_id = int(slots[p].item())
            t_id = int(tok[p].item())
            y_ref[p] = x_f32[t_id] @ ref_w_t[e_id].T

        y_ref_bf16 = y_ref.to(torch.bfloat16).float()
        bf16_max_abs = 0.0
        bf16_rel_err = 0.0
        for lmode in (0, 1, 2, 3):
            y_bf = lut4_silver_moe_gemm(
                x, slots, w_cuda, token_indices=tok, prebuilt_groups=pg, lut_mode=lmode
            ).float()
            diff = (y_bf - y_ref_bf16).abs()
            bf16_max_abs = max(bf16_max_abs, float(diff.max().item()))
            rel = float(diff.norm().item() / max(float(y_ref_bf16.norm().item()), 1e-8))
            bf16_rel_err = max(bf16_rel_err, rel)

        afp8_max_abs = 0.0
        afp8_rel_err = 0.0
        afp8_cos = 1.0
        for lmode in (0, 1, 2):
            y_fp8 = lut4_silver_moe_afp8_gemm(
                x, slots, w_cuda, token_indices=tok, prebuilt_groups=pg, lut_mode=lmode
            ).float()
            diff = (y_fp8 - y_ref).abs()
            afp8_max_abs = max(afp8_max_abs, float(diff.max().item()))
            rel = float(diff.norm().item() / max(float(y_ref.norm().item()), 1e-8))
            afp8_rel_err = max(afp8_rel_err, rel)
            cos = float(
                torch.nn.functional.cosine_similarity(
                    y_fp8.reshape(-1), y_ref.reshape(-1), dim=0
                ).item()
            )
            afp8_cos = min(afp8_cos, cos)

        results.append(
            {
                "name": name,
                "E": num_e,
                "N": n_rows,
                "K": k_cols,
                "P": p_pairs,
                "exact_bytes": w_cuda.nbytes,
                "bpw": round(w_cuda.bpw, 5),
                "fp8_dequant_0ulp": True,
                "bf16_dequant_0ulp": True,
                "bf16_max_abs_err": round(bf16_max_abs, 6),
                "bf16_rel_l2_err": round(bf16_rel_err, 6),
                "afp8_max_abs_err": round(afp8_max_abs, 6),
                "afp8_rel_l2_err": round(afp8_rel_err, 6),
                "afp8_min_cos": round(afp8_cos, 6),
            }
        )
    return results


def run_smem_codebook_ab(
    device: Any,
    l2_flush: Any,
    *,
    warmup: int = 15,
    iters: int = 50,
) -> list[dict[str, Any]]:
    """A/B test all 4 BF16 codebook layouts on SM86 Gemma 4 26B W13 + W2."""
    import torch  # noqa: PLC0415

    num_e, n13, k13, n2, k2 = 128, 1408, 2816, 2816, 704
    nib13, sel13, rs13 = make_random_shared11_tensors((num_e,), n13, k13, seed=501)
    nib2, sel2, rs2 = make_random_shared11_tensors((num_e,), n2, k2, seed=502)
    w13 = pack_lut4_silver_cuda_weights(nib13, sel13, rs13, device=device)
    w2 = pack_lut4_silver_cuda_weights(nib2, sel2, rs2, device=device)

    mode_names = {
        0: "m0_bf16_smem4k_rep4",
        1: "m1_bf16_smem1k_compact",
        2: "m2_bf16_ldg_l1",
        3: "m3_e4m3_smem4k_rep8_mad",
    }

    rows: list[dict[str, Any]] = []
    for p_val in (32, 128, 256, 768, 1536):
        slots, tok13, m_in = _make_moe_route(
            p_val, num_e, top_k=8, skewed=False, seed=600 + p_val, device=device
        )
        uniq_e = int(torch.unique(slots).numel())
        x13 = torch.randn((m_in, k13), dtype=torch.bfloat16, device=device)
        x2 = torch.randn((p_val, k2), dtype=torch.bfloat16, device=device)
        tok2 = torch.arange(p_val, dtype=torch.int32, device=device)
        pg13 = lut4_silver_moe_build_groups(slots, num_e, m_in, token_indices=tok13)
        pg2 = lut4_silver_moe_build_groups(slots, num_e, p_val, token_indices=tok2)

        rec: dict[str, Any] = {"P": p_val, "uniq_experts": uniq_e}
        for lmode, mname in mode_names.items():
            t13 = _time_cuda_op_us(
                functools.partial(
                    lut4_silver_moe_gemm,
                    x13,
                    slots,
                    w13,
                    token_indices=tok13,
                    prebuilt_groups=pg13,
                    skip_invalid_zero=True,
                    lut_mode=lmode,
                ),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t2 = _time_cuda_op_us(
                functools.partial(
                    lut4_silver_moe_gemm,
                    x2,
                    slots,
                    w2,
                    token_indices=tok2,
                    prebuilt_groups=pg2,
                    skip_invalid_zero=True,
                    lut_mode=lmode,
                ),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            rec[f"{mname}_w13_us"] = round(t13, 2)
            rec[f"{mname}_w2_us"] = round(t2, 2)
            rec[f"{mname}_tot_us"] = round(t13 + t2, 2)

        t_m0 = rec["m0_bf16_smem4k_rep4_tot_us"]
        rec["m0_vs_m1_compact_speedup"] = round(rec["m1_bf16_smem1k_compact_tot_us"] / t_m0, 3)
        rec["m0_vs_m2_ldg_speedup"] = round(rec["m2_bf16_ldg_l1_tot_us"] / t_m0, 3)
        rec["m0_vs_m3_mad_speedup"] = round(rec["m3_e4m3_smem4k_rep8_mad_tot_us"] / t_m0, 3)
        rows.append(rec)

    del w13, w2
    torch.cuda.empty_cache()
    return rows


def run_moe_head_to_head(
    device: Any,
    l2_flush: Any,
    *,
    warmup: int = 15,
    iters: int = 50,
    peak_bw_gbs: float = 760.0,
    default_lut_mode: int = 1,
) -> list[dict[str, Any]]:
    """Head-to-head SM86 Grouped MoE benchmark: `lut4_shared11` vs `lut5_sel` vs `esc7v2`."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )
    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
        lut5_sel_moe_gemm,
        pack_lut5_sel_moe_weights,
    )

    configs = [
        ("Gemma4-26B E=128", 128, 1408, 2816, 2816, 704, (8, 32, 64, 128, 256, 768, 1536)),
        ("Qwen4-35B-A3B E=128", 128, 1024, 2048, 2048, 512, (8, 32, 64, 128, 256, 768, 1536)),
        ("Gemma4-26B E=124 (SuperExp-4)", 124, 1408, 2816, 2816, 704, (24, 96, 192, 384, 768)),
    ]

    rows: list[dict[str, Any]] = []
    for c_idx, (cfg_name, num_e, n13, k13, n2, k2, p_values) in enumerate(configs):
        rng = np.random.default_rng(700 + c_idx)

        # 1. lut4_shared11 Silver (4.34375 bpw payload+sel, ZERO input_scale, ZERO K=704 pad)
        nib13, sel13, rs13 = make_random_shared11_tensors((num_e,), n13, k13, seed=710 + c_idx)
        nib2, sel2, rs2 = make_random_shared11_tensors((num_e,), n2, k2, seed=720 + c_idx)
        w13_l4 = pack_lut4_silver_cuda_weights(nib13, sel13, rs13, device=device)
        w2_l4 = pack_lut4_silver_cuda_weights(nib2, sel2, rs2, device=device)

        # 2. lut5_sel Gold MoE (g=64, 5.0625 bpw payload+sel, ZERO input_scale, ZERO K=704 pad)
        w13_l5 = pack_lut5_sel_moe_weights(
            rng.integers(0, 16, size=(num_e, n13, k13), dtype=np.uint8),
            rng.integers(0, 2, size=(num_e, n13, k13), dtype=np.uint8),
            rng.integers(0, 16, size=(num_e, n13, k13 // 64), dtype=np.uint8),
            rs13,
            group_size=64,
            device=device,
        )
        w2_l5 = pack_lut5_sel_moe_weights(
            rng.integers(0, 16, size=(num_e, n2, k2), dtype=np.uint8),
            rng.integers(0, 2, size=(num_e, n2, k2), dtype=np.uint8),
            rng.integers(0, 16, size=(num_e, n2, k2 // 64), dtype=np.uint8),
            rs2,
            group_size=64,
            device=device,
        )

        # 3. Legacy escape_int7_v2 Silver (~4.40 bpw: p4=55%, p5=35%, er=8%; W13 SINQ, W2 pad)
        q13_one = _sample_escape_matrix_realistic(
            n13, k13, p4=0.55, p5=0.35, er=0.08, seed=730 + c_idx
        )
        q13 = np.broadcast_to(q13_one, (num_e, n13, k13)).copy()
        is13 = np.ones((num_e, k13), dtype=np.float32)
        mp13, esc13, pb13, loc13, rsc13, isc13 = pack_escape_int7_v2_moe_for_gpu(
            q13, rs13, input_scale_2d=is13, device=device
        )

        q2_one = _sample_escape_matrix_realistic(
            n2, k2, p4=0.55, p5=0.35, er=0.08, seed=740 + c_idx
        )
        q2 = np.broadcast_to(q2_one, (num_e, n2, k2)).copy()
        mp2, esc2, pb2, loc2, rsc2, _ = pack_escape_int7_v2_moe_for_gpu(
            q2, rs2, input_scale_2d=None, device=device
        )

        w13_l4_bpe = w13_l4.nbytes / float(num_e)
        w2_l4_bpe = w2_l4.nbytes / float(num_e)
        w13_l5_bpe = w13_l5.nbytes / float(num_e)
        w2_l5_bpe = w2_l5.nbytes / float(num_e)
        weight_byte_ratio = (w13_l4_bpe + w2_l4_bpe) / (w13_l5_bpe + w2_l5_bpe)

        for skewed in (False, True):
            route_kind = "zipf" if skewed else "uniform"
            for p_val in p_values:
                slots, tok13, m_in = _make_moe_route(
                    p_val, num_e, top_k=8, skewed=skewed, seed=800 + p_val, device=device
                )
                uniq_e = int(torch.unique(slots).numel())
                x13 = torch.randn((m_in, k13), dtype=torch.bfloat16, device=device)
                x2 = torch.randn((p_val, k2), dtype=torch.bfloat16, device=device)
                tok2 = torch.arange(p_val, dtype=torch.int32, device=device)

                pg13 = lut4_silver_moe_build_groups(slots, num_e, m_in, token_indices=tok13)
                pg2 = lut4_silver_moe_build_groups(slots, num_e, p_val, token_indices=tok2)

                t13_l4 = _time_cuda_op_us(
                    functools.partial(
                        lut4_silver_moe_gemm,
                        x13,
                        slots,
                        w13_l4,
                        token_indices=tok13,
                        prebuilt_groups=pg13,
                        skip_invalid_zero=True,
                        lut_mode=default_lut_mode,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t2_l4 = _time_cuda_op_us(
                    functools.partial(
                        lut4_silver_moe_gemm,
                        x2,
                        slots,
                        w2_l4,
                        token_indices=tok2,
                        prebuilt_groups=pg2,
                        skip_invalid_zero=True,
                        lut_mode=default_lut_mode,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t13_l5 = _time_cuda_op_us(
                    functools.partial(
                        lut5_sel_moe_gemm,
                        x13,
                        slots,
                        w13_l5,
                        token_indices=tok13,
                        prebuilt_groups=pg13,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t2_l5 = _time_cuda_op_us(
                    functools.partial(
                        lut5_sel_moe_gemm,
                        x2,
                        slots,
                        w2_l5,
                        token_indices=tok2,
                        prebuilt_groups=pg2,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t13_e7 = _time_cuda_op_us(
                    functools.partial(
                        escape_int7_v2_moe_gemm,
                        x13,
                        slots,
                        mp13,
                        esc13,
                        pb13,
                        loc13,
                        rsc13,
                        input_scale=isc13,
                        token_indices=tok13,
                        prebuilt_groups=pg13,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t2_e7 = _time_cuda_op_us(
                    functools.partial(
                        escape_int7_v2_moe_gemm,
                        x2,
                        slots,
                        mp2,
                        esc2,
                        pb2,
                        loc2,
                        rsc2,
                        input_scale=None,
                        token_indices=tok2,
                        prebuilt_groups=pg2,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )

                tot_l4 = t13_l4 + t2_l4
                tot_l5 = t13_l5 + t2_l5
                tot_e7 = t13_e7 + t2_e7
                io_l4 = (
                    uniq_e * (w13_l4_bpe + w2_l4_bpe)
                    + (m_in * k13 + p_val * n13 + p_val * k2 + p_val * n2) * 2
                )
                bw_l4 = (io_l4 / (tot_l4 * 1e-6)) / 1e9
                rows.append(
                    {
                        "config": cfg_name,
                        "E": num_e,
                        "route": route_kind,
                        "P": p_val,
                        "uniq_experts": uniq_e,
                        "weight_byte_ratio_l4_vs_l5": round(weight_byte_ratio, 4),
                        "w13_lut4_us": round(t13_l4, 2),
                        "w13_lut5_us": round(t13_l5, 2),
                        "w13_esc7_us": round(t13_e7, 2),
                        "w13_vs_lut5": round(t13_l5 / t13_l4, 3),
                        "w13_vs_esc7": round(t13_e7 / t13_l4, 3),
                        "w2_lut4_us": round(t2_l4, 2),
                        "w2_lut5_us": round(t2_l5, 2),
                        "w2_esc7_us": round(t2_e7, 2),
                        "w2_vs_lut5": round(t2_l5 / t2_l4, 3),
                        "w2_vs_esc7": round(t2_e7 / t2_l4, 3),
                        "tot_lut4_us": round(tot_l4, 2),
                        "tot_lut5_us": round(tot_l5, 2),
                        "tot_esc7_us": round(tot_e7, 2),
                        "tot_vs_lut5": round(tot_l5 / tot_l4, 3),
                        "tot_vs_esc7": round(tot_e7 / tot_l4, 3),
                        "eff_bw_gbs": round(bw_l4, 1),
                        "eff_bw_pct": round((bw_l4 / peak_bw_gbs) * 100.0, 1)
                        if peak_bw_gbs > 0
                        else 0.0,
                    }
                )

        del (
            w13_l4,
            w2_l4,
            w13_l5,
            w2_l5,
            mp13,
            esc13,
            pb13,
            loc13,
            rsc13,
            isc13,
            mp2,
            esc2,
            pb2,
            loc2,
            rsc2,
        )
        torch.cuda.empty_cache()
    return rows


def _geomean(vals: Sequence[float]) -> float:
    pos = [float(v) for v in vals if float(v) > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate 2 5-SM ptxas Audit & SM86 Bench for MoE Silver lut4_shared11"
    )
    parser.add_argument("--ptxas-audit", action="store_true", help="Run 5-SM ptxas -v audit.")
    parser.add_argument("--parity", action="store_true", help="Run GPU numerical parity checks.")
    parser.add_argument("--ab", action="store_true", help="Run SM86 SMEM codebook A/B.")
    parser.add_argument("--bench", action="store_true", help="Run SM86 MoE head-to-head.")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations (default: 50).")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations (default: 15).")
    parser.add_argument("--lut-mode", type=int, default=1, help="Default BF16 lut_mode (0..3).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if not any((args.ptxas_audit, args.parity, args.ab, args.bench)):
        args.ptxas_audit = True
        args.parity = True
        args.ab = True
        args.bench = True

    report: dict[str, Any] = {}

    if args.ptxas_audit:
        audit = run_5sm_ptxas_audit(fail_on_error=True)
        report["ptxas_5sm"] = audit
        print(f"=== 5-SM ptxas -v Audit (CUDA {audit['nvcc_release']}) ===")
        for arch in audit["archs"]:
            r = audit["results"][arch]
            print(
                f"  {arch:6s}: entries={r['num_entries']:2d} helpers={r['num_helpers']:2d} "
                f"regs=[{r['min_regs']:2d}..{r['max_regs']:3d}] "
                f"BF16_MT12={r['bf16_mt12_mode0_max_regs']:2d}({r['bf16_mt12_all_max_regs']:2d}) "
                f"[{r['bf16_mt12_ctas_per_sm']} CTA/SM] "
                f"AFP8_MT12={r['afp8_mt12_mode0_max_regs']:2d}({r['afp8_mt12_all_max_regs']:2d}) "
                f"[{r['afp8_mt12_ctas_per_sm']} CTA/SM] "
                f"stack={r['stack_bytes']}B spill={r['spill_stores']}/{r['spill_loads']}B "
                f"[{'PASS' if r['passed'] else 'FAIL'}]"
            )

    if args.parity or args.ab or args.bench:
        import torch  # noqa: PLC0415

        dev = torch.device("cuda:0")
        tel = _query_gpu_telemetry(0)
        report["gpu"] = tel
        l2_flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 64 MiB

        if args.parity:
            parity_rows = run_numerical_parity_suite(dev)
            report["parity"] = parity_rows
            print("\n=== GPU Numerical Parity vs Gate 1 Reference ===")
            for r in parity_rows:
                print(
                    f"  {r['name']:16s} [{r['E']}x{r['N']}x{r['K']}] "
                    f"bpw={r['bpw']:.5f} 0-ULP=OK "
                    f"BF16(max={r['bf16_max_abs_err']:.5f}, rel={r['bf16_rel_l2_err']:.5f}) "
                    f"AFP8(cos={r['afp8_min_cos']:.6f}, rel={r['afp8_rel_l2_err']:.5f})"
                )

        if args.ab:
            ab_rows = run_smem_codebook_ab(dev, l2_flush, warmup=args.warmup, iters=args.iters)
            report["smem_codebook_ab"] = ab_rows
            print("\n=== SM86 SMEM Codebook & Decode Path A/B (Gemma4-26B E=128 W13+W2) ===")
            for r in ab_rows:
                print(
                    f"  P={r['P']:4d} (U={r['uniq_experts']:3d}): "
                    f"m0(4K_rep4)={r['m0_bf16_smem4k_rep4_tot_us']:6.1f}us | "
                    f"m1(1K_cmp)={r['m1_bf16_smem1k_compact_tot_us']:6.1f}us "
                    f"({r['m0_vs_m1_compact_speedup']:.3f}x) | "
                    f"m2(ldg)={r['m2_bf16_ldg_l1_tot_us']:6.1f}us "
                    f"({r['m0_vs_m2_ldg_speedup']:.3f}x) | "
                    f"m3(4K_e4m3_mad)={r['m3_e4m3_smem4k_rep8_mad_tot_us']:6.1f}us "
                    f"({r['m0_vs_m3_mad_speedup']:.3f}x)"
                )

        if args.bench:
            moe_rows = run_moe_head_to_head(
                dev,
                l2_flush,
                warmup=args.warmup,
                iters=args.iters,
                peak_bw_gbs=float(tel["peak_bw_gbs"] or 760.0),
                default_lut_mode=args.lut_mode,
            )
            report["moe_head_to_head"] = moe_rows
            g_vs_l5 = _geomean([r["tot_vs_lut5"] for r in moe_rows])
            g_vs_e7 = _geomean([r["tot_vs_esc7"] for r in moe_rows])
            g_gemma_vs_l5 = _geomean(
                [r["tot_vs_lut5"] for r in moe_rows if r["config"] == "Gemma4-26B E=128"]
            )
            g_qwen_vs_l5 = _geomean(
                [r["tot_vs_lut5"] for r in moe_rows if r["config"] == "Qwen4-35B-A3B E=128"]
            )
            report["summary"] = {
                "default_lut_mode": args.lut_mode,
                "geomean_vs_lut5_all": round(g_vs_l5, 4),
                "geomean_vs_lut5_gemma4_e128": round(g_gemma_vs_l5, 4),
                "geomean_vs_lut5_qwen4_e128": round(g_qwen_vs_l5, 4),
                "geomean_vs_esc7_silver_all": round(g_vs_e7, 4),
                "peak_eff_bw_gbs": max(r["eff_bw_gbs"] for r in moe_rows),
                "peak_eff_bw_pct": max(r["eff_bw_pct"] for r in moe_rows),
            }
            print("\n=== SM86 Grouped MoE Head-to-Head (lut4_shared11 vs lut5_sel vs esc7v2) ===")
            for r in moe_rows:
                w13_s = f"{r['w13_lut4_us']:6.1f}/{r['w13_lut5_us']:6.1f}/{r['w13_esc7_us']:6.1f}"
                w2_s = f"{r['w2_lut4_us']:5.1f}/{r['w2_lut5_us']:5.1f}/{r['w2_esc7_us']:5.1f}"
                print(
                    f"  {r['config']:28s} {r['route']:7s} P={r['P']:4d} (U={r['uniq_experts']:3d}):"
                    f" W13 {w13_s}us ({r['w13_vs_lut5']:.3f}x l5) |"
                    f" W2 {w2_s}us ({r['w2_vs_lut5']:.3f}x l5) |"
                    f" TOT {r['tot_vs_lut5']:.3f}x l5 / {r['tot_vs_esc7']:.3f}x e7 |"
                    f" {r['eff_bw_gbs']:5.1f} GB/s ({r['eff_bw_pct']:4.1f}%)"
                )
            print(
                f"\nSUMMARY: geomean vs lut5_sel = {g_vs_l5:.3f}x "
                f"(Gemma4={g_gemma_vs_l5:.3f}x, Qwen4={g_qwen_vs_l5:.3f}x) | "
                f"geomean vs esc7v2 Silver = {g_vs_e7:.3f}x | "
                f"peak BW = {report['summary']['peak_eff_bw_gbs']:.1f} GB/s "
                f"({report['summary']['peak_eff_bw_pct']:.1f}%)"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
