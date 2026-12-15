"""Pre-Swizzled 64-Profile Shared-Selector E4M3 LUT4 Silver MoE codec and CUDA wrappers.

Production Gate 3 module for Format `"0.3"` fixed-width MoE Silver (`lut4_silver`):
- Global 512-byte `64 x 8` positive-normal FP8 E4M3 codebook `V` (SHA-256 `c0fab901...`, 0-ULP in
  FP8 E4M3 and BF16).
- Pre-swizzled `(N16, K64)` fixed-stride MMA-fragment layout (`556 B / N16xK64` = `4.34375 bpw`):
    * `q_nib`:     `uint32 [..., num_n16, num_k64, 32, 4]` (512 B / tile, 128-bit coalesced load)
    * `q_sel`:     `uint32 [..., num_n16, num_k64, 11]`    ( 44 B / tile, 11-bit shared parity/K32)
    * `row_scale`: `float32 [..., N]`
- ZERO `input_scale` tensors (`NO_SINQ`) and ZERO `K=704` padding bytes (`704 = 11 x 64`).
- Cleanly expert/row/K-block sliceable for EP and TP (0-ULP K32 repack for `K=704 -> K=352`).

Avoids top-level `torch` imports so CPU-only workspace gates run without PyTorch.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.schema import (
    LUT4_CODEBOOK_SHA256 as LUT4_CODEBOOK_SHA256,
)
from bitloom_core.schema import (
    LUT4_E4M3_B64 as LUT4_E4M3_B64,
)

from bitloom_kernels.jit import (
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    get_kernel_extension_spec,
    is_kernel_extension_cuda_available,
    load_prebuilt_extension_so,
)
from bitloom_kernels.lut5_sel import decode_e4m3_u8_to_f32

if TYPE_CHECKING:
    import torch

LUT4_SILVER_EXTENSION_SPEC = get_kernel_extension_spec("lut4_silver")
LUT4_CODEBOOK_BYTES = 512

# Gate 2 optimal LUT decode modes (C++ default is 0; Python defaults select measured winners):
# - BF16 Grouped MoE: lut_mode=1 (1 KiB compact SMEM + split BF16 PRMT, 0-spill 5-SM)
# - A-FP8 Grouped MoE: lut_mode=0 (direct E4M3 PRMT + LOP3 -> m16n8k32 TC)
DEFAULT_LUT4_BF16_LUT_MODE = 1
DEFAULT_LUT4_AFP8_LUT_MODE = 0

_LOADED_LUT4_SILVER_SO_PATH: Path | None = None
_LUT4_SILVER_OPS_READY = False
_LUT4_SILVER_FAKE_REGISTERED = False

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
_MMA_CHUNK_PERM = (0, 2, 1, 3)  # involution on (num_k32, 4, 8) -> (num_k32, 2, 16)


def parse_lut4_e4m3_bytes(b64_str: str = LUT4_E4M3_B64) -> np.ndarray:
    """Decode and SHA-256-verify the 512-byte `(64, 8)` uint8 FP8 E4M3 codebook `V`."""
    raw = base64.b64decode(b64_str)
    if len(raw) != LUT4_CODEBOOK_BYTES:
        raise ValueError(f"Expected {LUT4_CODEBOOK_BYTES} codebook bytes, got {len(raw)}")
    digest = hashlib.sha256(raw).hexdigest()
    if b64_str == LUT4_E4M3_B64 and digest != LUT4_CODEBOOK_SHA256:
        raise AssertionError(
            f"LUT4 codebook SHA-256 mismatch: got {digest}, expected {LUT4_CODEBOOK_SHA256}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(64, 8).copy()


def csrc_lut4_silver_dir() -> Path:
    """Return the directory containing `lut4_silver` CUDA/C++ extension sources."""
    return csrc_dir_for("lut4_silver")


def is_lut4_silver_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=min_sm CUDA GPU + prebuilt `.so` or sources & toolchain."""
    return is_kernel_extension_cuda_available(
        "lut4_silver",
        loaded_so_path=_LOADED_LUT4_SILVER_SO_PATH,
        min_sm=min_sm,
    )


def load_lut4_silver_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled `bitloom::lut4_silver_*` CUDA extension."""
    global _LOADED_LUT4_SILVER_SO_PATH
    if _LOADED_LUT4_SILVER_SO_PATH is not None and not force_rebuild:
        return _LOADED_LUT4_SILVER_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom lut4_silver kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom lut4_silver CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            LUT4_SILVER_EXTENSION_SPEC.name,
            target_arch=arch,
            source_dir=csrc_lut4_silver_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_LUT4_SILVER_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        LUT4_SILVER_EXTENSION_SPEC,
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_LUT4_SILVER_SO_PATH = so_path
    return so_path


def ensure_lut4_silver_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure `bitloom::lut4_silver_*` CUDA ops and their FakeTensor impls are registered."""
    global _LUT4_SILVER_OPS_READY, _LUT4_SILVER_FAKE_REGISTERED
    if _LUT4_SILVER_OPS_READY:
        return

    load_lut4_silver_extension(arch=arch, verbose=verbose)

    if not _LUT4_SILVER_FAKE_REGISTERED:
        from bitloom_kernels._ops_fake import _register_fake_lut4_silver_ops  # noqa: PLC0415

        _register_fake_lut4_silver_ops()
        _LUT4_SILVER_FAKE_REGISTERED = True

    _LUT4_SILVER_OPS_READY = True


# ---------------------------------------------------------------------------
# Pure-NumPy Pre-Swizzled Reference Codec (556 B / N16xK64, Zero K=704 Pad)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lut4SilverPack:
    """Pure-NumPy pre-swizzled representation of 2D `[N, K]` or 3D `[E, N, K]` weights."""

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
    """Pack logical `(nibbles [..., N, K], selectors [..., N, ceil(K/32), 2], row_scale [..., N])`.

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
    s_t = sel_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 2).astype(np.uint32)
    s_t = np.transpose(s_t, (0, 1, 4, 3, 5, 2, 6))  # [B, N16, K64, 8(g), 2(hk), 2(hr), 2(A/B)]
    ua = s_t[..., 0]
    ub = s_t[..., 1]
    a5 = ua >> np.uint32(1)
    b5 = ub >> np.uint32(1)
    h1 = ua & np.uint32(1)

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

    p32 = (a20 | ((b20 & np.uint32(0xFFF)) << np.uint32(20))).astype(np.uint32)
    p8 = ((b20 >> np.uint32(12)) & np.uint32(0xFF)).astype(np.uint32)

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


def unpack_lut4_silver_logical_numpy(pack: Lut4SilverPack) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact logical `(nibbles [..., N, K], selectors [..., N, ceil(K/32), 2])` uint8."""
    is_3d = pack.num_experts is not None
    q_nib = pack.q_nib if is_3d else pack.q_nib[None, ...]
    q_sel = pack.q_sel if is_3d else pack.q_sel[None, ...]

    b_sz, num_n16, num_k64, _, _ = q_nib.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    num_k32 = (pack.in_features + 31) // 32

    # Unpack q_nib -> logical [B, N, K] uint8
    words = q_nib.reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2)
    nibs_swz = ((words[..., None] >> _NIB_SHIFTS) & np.uint32(0xF)).astype(np.uint8)
    nibs_tr = np.transpose(nibs_swz, (0, 1, 6, 3, 2, 5, 4, 7))
    nib_full = np.empty((b_sz, num_n16, 2, 8, num_k64, 2, 32), dtype=np.uint8)
    for t_idx in range(4):
        nib_full[..., _HALF_COL_MAP[t_idx]] = nibs_tr[..., t_idx, :]
    nib_out = np.ascontiguousarray(
        nib_full.reshape(b_sz, n_pad, k_pad)[:, : pack.out_features, : pack.in_features]
    )

    # Unpack q_sel -> logical [B, N, ceil(K/32), 2] uint8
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
    sel_full = np.empty((b_sz, num_n16, 2, 8, num_k64, 2, 2), dtype=np.uint8)
    for slot in range(4):
        hk = slot >> 1
        hr = slot & 1
        shift5 = np.uint32(slot * 5)
        h_bit = (h4 >> np.uint32(slot)) & np.uint32(1)
        ua = ((((p32 >> shift5) & np.uint32(0x1F)) << np.uint32(1)) | h_bit).astype(np.uint8)
        ub = ((((b20 >> shift5) & np.uint32(0x1F)) << np.uint32(1)) | h_bit).astype(np.uint8)
        sel_full[:, :, hr, :, :, hk, 0] = np.transpose(ua, (0, 1, 3, 2))
        sel_full[:, :, hr, :, :, hk, 1] = np.transpose(ub, (0, 1, 3, 2))

    sel_out = np.ascontiguousarray(
        sel_full.reshape(b_sz, n_pad, num_k64 * 2, 2)[:, : pack.out_features, :num_k32, :]
    )
    if not is_3d:
        return nib_out[0], sel_out[0]
    return nib_out, sel_out


def unpack_lut4_silver_fp8_numpy(pack: Lut4SilverPack) -> np.ndarray:
    """Decode pre-swizzled `Lut4SilverPack` back to exact `[..., N, K]` uint8 FP8 E4M3 bytes."""
    v_u8 = parse_lut4_e4m3_bytes()
    is_3d = pack.num_experts is not None
    q_nib = pack.q_nib if is_3d else pack.q_nib[None, ...]
    q_sel = pack.q_sel if is_3d else pack.q_sel[None, ...]

    b_sz, num_n16, num_k64, _, _ = q_nib.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64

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

    words = q_nib.reshape(b_sz, num_n16, num_k64, 8, 4, 4)
    nibs = ((words[..., None] >> _NIB_SHIFTS) & np.uint32(0xF)).astype(np.uint8)
    mag = (nibs & np.uint8(0x7)).astype(np.int64)
    sgn = ((nibs & np.uint8(0x8)) << np.uint8(4)).astype(np.uint8)
    u_exp = np.broadcast_to(u_lane[..., None], mag.shape).astype(np.int64)
    fp8_swz = (v_u8[u_exp, mag] | sgn).reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2, 8)

    fp8_tr = np.transpose(fp8_swz, (0, 1, 6, 3, 2, 5, 4, 7))
    out = np.empty((b_sz, num_n16, 2, 8, num_k64, 2, 32), dtype=np.uint8)
    for t_idx in range(4):
        out[..., _HALF_COL_MAP[t_idx]] = fp8_tr[..., t_idx, :]
    trimmed = out.reshape(b_sz, n_pad, k_pad)[:, : pack.out_features, : pack.in_features]
    return np.ascontiguousarray(trimmed if is_3d else trimmed[0])


def unpack_lut4_silver_f32_numpy(
    pack: Lut4SilverPack, *, apply_row_scale: bool = True
) -> np.ndarray:
    """Decode pre-swizzled `Lut4SilverPack` to exact float32 (optionally multiplied by scale)."""
    fp8_u8 = unpack_lut4_silver_fp8_numpy(pack)
    vals = decode_e4m3_u8_to_f32(fp8_u8)
    if apply_row_scale:
        vals = vals * pack.row_scale[..., None]
    return vals.astype(np.float32)


def slice_lut4_silver_n_numpy(pack: Lut4SilverPack, n_start: int, n_end: int) -> Lut4SilverPack:
    """Zero-unpack TP row slice along `N` (requires `n_start % 16 == 0`)."""
    if n_start < 0 or n_end > pack.out_features or n_start >= n_end or (n_start % 16) != 0:
        raise ValueError(f"Invalid N16-aligned slice [{n_start}:{n_end}] for N={pack.out_features}")
    nb0 = n_start // 16
    nb1 = nb0 + (n_end - n_start + 15) // 16
    if pack.num_experts is not None:
        return Lut4SilverPack(
            q_nib=np.ascontiguousarray(pack.q_nib[:, nb0:nb1]),
            q_sel=np.ascontiguousarray(pack.q_sel[:, nb0:nb1]),
            row_scale=np.ascontiguousarray(pack.row_scale[:, n_start:n_end]),
            out_features=int(n_end - n_start),
            in_features=pack.in_features,
            num_experts=pack.num_experts,
        )
    return Lut4SilverPack(
        q_nib=np.ascontiguousarray(pack.q_nib[nb0:nb1]),
        q_sel=np.ascontiguousarray(pack.q_sel[nb0:nb1]),
        row_scale=np.ascontiguousarray(pack.row_scale[n_start:n_end]),
        out_features=int(n_end - n_start),
        in_features=pack.in_features,
        num_experts=None,
    )


def slice_lut4_silver_k_numpy(pack: Lut4SilverPack, k_start: int, k_end: int) -> Lut4SilverPack:
    """Slice `Lut4SilverPack` along `K`: zero-unpack on K64 alignment, 0-ULP repack on K32."""
    if k_start < 0 or k_end > pack.in_features or k_start >= k_end:
        raise ValueError(f"Invalid K slice [{k_start}:{k_end}] for K={pack.in_features}")
    k_count = k_end - k_start
    if (k_start % 64) == 0 and ((k_count % 64) == 0 or k_end == pack.in_features):
        kb0 = k_start // 64
        kb1 = kb0 + (k_count + 63) // 64
        if pack.num_experts is not None:
            return Lut4SilverPack(
                q_nib=np.ascontiguousarray(pack.q_nib[:, :, kb0:kb1]),
                q_sel=np.ascontiguousarray(pack.q_sel[:, :, kb0:kb1]),
                row_scale=np.ascontiguousarray(pack.row_scale.copy()),
                out_features=pack.out_features,
                in_features=k_count,
                num_experts=pack.num_experts,
            )
        return Lut4SilverPack(
            q_nib=np.ascontiguousarray(pack.q_nib[:, kb0:kb1]),
            q_sel=np.ascontiguousarray(pack.q_sel[:, kb0:kb1]),
            row_scale=np.ascontiguousarray(pack.row_scale.copy()),
            out_features=pack.out_features,
            in_features=k_count,
            num_experts=None,
        )

    # Unaligned K64 fallback (e.g. K=704 TP=2 -> [0:352] / [352:704]): 0-ULP repack on K32.
    if (k_start % 32) != 0:
        raise ValueError(
            f"Unaligned LUT4 Silver K slice [{k_start}:{k_end}] is not divisible by 32"
        )
    nib, sel = unpack_lut4_silver_logical_numpy(pack)
    g0 = k_start // 32
    g1 = (k_end + 31) // 32
    return pack_lut4_silver_numpy(
        nib[..., k_start:k_end],
        sel[..., g0:g1, :],
        pack.row_scale.copy(),
    )


def slice_lut4_silver_experts_numpy(
    pack: Lut4SilverPack, e_start: int, e_end: int
) -> Lut4SilverPack:
    """Zero-unpack EP expert slice along `E`."""
    if pack.num_experts is None:
        raise ValueError("slice_lut4_silver_experts_numpy requires a 3D MoE Lut4SilverPack")
    if e_start < 0 or e_end > pack.num_experts or e_start >= e_end:
        raise ValueError(f"Invalid expert slice [{e_start}:{e_end}] for E={pack.num_experts}")
    return Lut4SilverPack(
        q_nib=np.ascontiguousarray(pack.q_nib[e_start:e_end]),
        q_sel=np.ascontiguousarray(pack.q_sel[e_start:e_end]),
        row_scale=np.ascontiguousarray(pack.row_scale[e_start:e_end]),
        out_features=pack.out_features,
        in_features=pack.in_features,
        num_experts=int(e_end - e_start),
    )


# ---------------------------------------------------------------------------
# GPU Containers, PyTorch/Triton Quantizer & CUDA/CPU Op Wrappers
# ---------------------------------------------------------------------------


@dataclass
class Lut4SilverMoEWeights:
    """Device-resident pre-swizzled 3D MoE `lut4_silver` weights (`556 B / N16xK64`, NO-SINQ)."""

    q_nib: torch.Tensor  # uint32 [E, num_n16, num_k64, 32, 4]
    q_sel: torch.Tensor  # uint32 [E, num_n16, num_k64, 11]
    row_scales: torch.Tensor  # float32 [E, N]
    num_experts: int
    out_features: int
    in_features: int

    @property
    def nbytes(self) -> int:
        return (
            int(self.q_nib.numel() * self.q_nib.element_size())
            + int(self.q_sel.numel() * self.q_sel.element_size())
            + int(self.row_scales.numel() * self.row_scales.element_size())
        )

    @property
    def bpw(self) -> float:
        elems = self.num_experts * self.out_features * self.in_features
        return (self.nbytes * 8.0) / float(elems) if elems > 0 else 0.0


_TRITON_LUT4_KERNEL_CACHE: dict[str, Any] = {}


def _get_triton_lut4_shared11_kernel() -> Any | None:
    """Lazily compile/cache the fused single-launch Triton `lut4_shared11` grid-search kernel."""
    if "kernel" in _TRITON_LUT4_KERNEL_CACHE:
        return _TRITON_LUT4_KERNEL_CACHE["kernel"]
    try:
        import triton  # noqa: PLC0415
        import triton.language as tl  # noqa: PLC0415
    except ImportError:
        _TRITON_LUT4_KERNEL_CACHE["kernel"] = None
        return None

    @triton.jit
    def _lut4_shared11_all_j_kernel(
        abs_mma_ptr,
        mask_mma_ptr,
        row_rms_ptr,
        j_mult_ptr,
        v_ptr,
        h_ptr,
        out_e_ptr,
        out_u_ptr,
        n_rows,
        num_k32,
        num_j: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // num_k32
        k32 = pid % num_k32
        if row >= n_rows:
            return

        r_rms = tl.load(row_rms_ptr + row)
        base = (row * num_k32 + k32) * 32
        mbase = k32 * 32
        offs16 = tl.arange(0, 16)
        a_a = tl.load(abs_mma_ptr + base + offs16)
        a_b = tl.load(abs_mma_ptr + base + 16 + offs16)
        m_a = tl.load(mask_mma_ptr + mbase + offs16)[None, :]
        m_b = tl.load(mask_mma_ptr + mbase + 16 + offs16)[None, :]

        u = tl.arange(0, 64)
        v0 = tl.load(v_ptr + u * 8 + 0)[:, None]
        v1 = tl.load(v_ptr + u * 8 + 1)[:, None]
        v2 = tl.load(v_ptr + u * 8 + 2)[:, None]
        v3 = tl.load(v_ptr + u * 8 + 3)[:, None]
        v4 = tl.load(v_ptr + u * 8 + 4)[:, None]
        v5 = tl.load(v_ptr + u * 8 + 5)[:, None]
        v6 = tl.load(v_ptr + u * 8 + 6)[:, None]
        v7 = tl.load(v_ptr + u * 8 + 7)[:, None]

        h0 = tl.load(h_ptr + u * 7 + 0)[:, None]
        h1 = tl.load(h_ptr + u * 7 + 1)[:, None]
        h2 = tl.load(h_ptr + u * 7 + 2)[:, None]
        h3 = tl.load(h_ptr + u * 7 + 3)[:, None]
        h4 = tl.load(h_ptr + u * 7 + 4)[:, None]
        h5 = tl.load(h_ptr + u * 7 + 5)[:, None]
        h6 = tl.load(h_ptr + u * 7 + 6)[:, None]

        stride_j = n_rows * num_k32
        is_odd = (u & 1) == 1

        for ji in range(num_j):
            mult = tl.load(j_mult_ptr + ji)
            s = r_rms * mult
            inv_s = 1.0 / s

            za2 = (a_a * inv_s)[None, :]
            qa = tl.where(
                za2 <= h0,
                v0,
                tl.where(
                    za2 <= h1,
                    v1,
                    tl.where(
                        za2 <= h2,
                        v2,
                        tl.where(
                            za2 <= h3,
                            v3,
                            tl.where(
                                za2 <= h4,
                                v4,
                                tl.where(za2 <= h5, v5, tl.where(za2 <= h6, v6, v7)),
                            ),
                        ),
                    ),
                ),
            )
            da = (qa * s - a_a[None, :]) * m_a
            ea = tl.sum(da * da, axis=1)

            zb2 = (a_b * inv_s)[None, :]
            qb = tl.where(
                zb2 <= h0,
                v0,
                tl.where(
                    zb2 <= h1,
                    v1,
                    tl.where(
                        zb2 <= h2,
                        v2,
                        tl.where(
                            zb2 <= h3,
                            v3,
                            tl.where(
                                zb2 <= h4,
                                v4,
                                tl.where(zb2 <= h5, v5, tl.where(zb2 <= h6, v6, v7)),
                            ),
                        ),
                    ),
                ),
            )
            db = (qb * s - a_b[None, :]) * m_b
            eb = tl.sum(db * db, axis=1)

            ea0 = tl.where(is_odd, float("inf"), ea)
            eb0 = tl.where(is_odd, float("inf"), eb)
            ea1 = tl.where(is_odd, ea, float("inf"))
            eb1 = tl.where(is_odd, eb, float("inf"))
            mina0, ua0 = tl.min(ea0, axis=0, return_indices=True)
            minb0, ub0 = tl.min(eb0, axis=0, return_indices=True)
            mina1, ua1 = tl.min(ea1, axis=0, return_indices=True)
            minb1, ub1 = tl.min(eb1, axis=0, return_indices=True)
            j0 = mina0 + minb0
            j1 = mina1 + minb1
            pick1 = j1 < j0
            min_e = tl.where(pick1, j1, j0)
            ua = tl.where(pick1, ua1, ua0)
            ub = tl.where(pick1, ub1, ub0)

            idx_out = ji * stride_j + pid
            tl.store(out_e_ptr + idx_out, min_e)
            tl.store(out_u_ptr + idx_out * 2 + 0, ua.to(tl.int16))
            tl.store(out_u_ptr + idx_out * 2 + 1, ub.to(tl.int16))

    _TRITON_LUT4_KERNEL_CACHE["kernel"] = _lut4_shared11_all_j_kernel
    return _lut4_shared11_all_j_kernel


def quantize_lut4_silver_indices_torch(
    weight: Any,
    *,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 10,
    chunk_rows: int = 256,
    use_triton: bool = True,
) -> tuple[Any, Any, Any]:
    """Quantize a 2D `[N, K]` tensor (NO-SINQ) into `(nibbles_u8, selectors_u8, row_scale_f32)`.

    Uses exact MMA-interleaved `g=16` (`Group A = K[0:8]+K[16:24]`, `Group B = K[8:16]+K[24:32]`)
    `lut4_shared11` parity-constrained selection with 1-step closed-form L2 row-scale refinement.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")

    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    v_f32 = decode_e4m3_u8_to_f32(parse_lut4_e4m3_bytes())
    v_t = torch.from_numpy(v_f32).to(device=dev, dtype=torch.float32).contiguous()  # [64, 8]
    h_t = (0.5 * (v_t[:, 1:] + v_t[:, :-1])).contiguous()  # [64, 7]

    triton_kernel = (
        _get_triton_lut4_shared11_kernel() if (use_triton and dev.type == "cuda") else None
    )
    j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max + 1)]
    num_j = len(j_exps)
    j_mults_t = torch.tensor(j_exps, device=dev, dtype=torch.float32)

    with torch.no_grad():
        w_f32 = weight.to(dtype=torch.float32)
        abs_w = w_f32.abs()
        pad_k = (32 - (cols % 32)) % 32
        k_pad = cols + pad_k
        num_k32 = k_pad // 32

        if pad_k > 0:
            mask_full = torch.cat(
                [
                    torch.ones((cols,), device=dev, dtype=torch.float32),
                    torch.zeros((pad_k,), device=dev, dtype=torch.float32),
                ]
            )
        else:
            mask_full = torch.ones((cols,), device=dev, dtype=torch.float32)

        perm_idx = torch.tensor(_MMA_CHUNK_PERM, device=dev, dtype=torch.long)
        mask_mma = (
            mask_full.view(num_k32, 4, 8)
            .index_select(1, perm_idx)
            .reshape(num_k32, 32)
            .contiguous()
        )
        row_rms = abs_w.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-20) / 16.0

        nib_out = torch.empty((rows, cols), dtype=torch.uint8, device=dev)
        sel_out = torch.empty((rows, num_k32, 2), dtype=torch.uint8, device=dev)
        scale_out = torch.empty((rows,), dtype=torch.float32, device=dev)
        is_neg = w_f32 < 0

        eff_chunk = max(chunk_rows, 2048) if triton_kernel is not None else chunk_rows
        for r0 in range(0, rows, eff_chunk):
            r1 = min(r0 + eff_chunk, rows)
            bsz = r1 - r0
            abs_c = abs_w[r0:r1]
            r_c = row_rms[r0:r1]
            abs_pad = F.pad(abs_c, (0, pad_k), value=0.0) if pad_k > 0 else abs_c
            abs_mma = (
                abs_pad.view(bsz, num_k32, 4, 8)
                .index_select(2, perm_idx)
                .reshape(bsz, num_k32, 32)
                .contiguous()
            )

            if triton_kernel is not None:
                out_e = torch.empty((num_j, bsz, num_k32), device=dev, dtype=torch.float32)
                out_u = torch.empty((num_j, bsz, num_k32, 2), device=dev, dtype=torch.int16)
                triton_kernel[(bsz * num_k32,)](
                    abs_mma,
                    mask_mma,
                    r_c.squeeze(1).contiguous(),
                    j_mults_t,
                    v_t,
                    h_t,
                    out_e,
                    out_u,
                    bsz,
                    num_k32,
                    num_j=num_j,
                )
                row_losses = out_e.sum(dim=2)
                best_ji = row_losses.argmin(dim=0)
                best_s = r_c * j_mults_t[best_ji].unsqueeze(1)
                row_idx = torch.arange(bsz, device=dev)
                best_u = out_u[best_ji, row_idx].to(dtype=torch.int64)
            else:
                best_loss = torch.full((bsz, 1), float("inf"), dtype=torch.float32, device=dev)
                best_u = torch.zeros((bsz, num_k32, 2), dtype=torch.int64, device=dev)
                best_s = torch.ones((bsz, 1), dtype=torch.float32, device=dev)
                mask_bcast = mask_mma.view(1, 1, num_k32, 2, 16)
                abs_mma_5d = abs_mma.view(1, bsz, num_k32, 2, 16)

                for mult in j_exps:
                    s = r_c * mult
                    z_flat = (abs_mma / s.unsqueeze(-1)).reshape(1, -1).expand(64, -1).contiguous()
                    idx = torch.searchsorted(h_t, z_flat)
                    q = v_t.gather(1, idx).view(64, bsz, num_k32, 2, 16) * s.view(1, bsz, 1, 1, 1)
                    err_g = ((q - abs_mma_5d) * mask_bcast).square().sum(dim=-1)
                    err_p = err_g.view(32, 2, bsz, num_k32, 2)
                    min_a, arg_a = err_p[..., 0].min(dim=0)
                    min_b, arg_b = err_p[..., 1].min(dim=0)
                    joint = min_a + min_b
                    bh = (joint[1] < joint[0]).to(torch.int64)
                    min_j = torch.where(bh == 1, joint[1], joint[0])
                    best_a = torch.where(bh == 1, arg_a[1], arg_a[0])
                    best_b = torch.where(bh == 1, arg_b[1], arg_b[0])
                    arg_u = torch.stack([2 * best_a + bh, 2 * best_b + bh], dim=-1)
                    loss = min_j.sum(dim=1, keepdim=True)

                    better = loss < best_loss
                    best_loss = torch.where(better, loss, best_loss)
                    best_s = torch.where(better, s, best_s)
                    best_u = torch.where(better.unsqueeze(-1), arg_u, best_u)

            h_sel = h_t[best_u]  # [B, num_k32, 2, 7]
            v_sel = v_t[best_u]  # [B, num_k32, 2, 8]
            z_best = (abs_mma / best_s.unsqueeze(-1)).view(bsz, num_k32, 2, 16).contiguous()
            a_mma = torch.searchsorted(h_sel, z_best)  # [B, num_k32, 2, 16]
            a_cols = (
                a_mma.view(bsz, num_k32, 4, 8)
                .index_select(2, perm_idx)
                .reshape(bsz, k_pad)[:, :cols]
                .to(dtype=torch.uint8)
            )
            nib_out[r0:r1] = a_cols | (is_neg[r0:r1].to(dtype=torch.uint8) << 3)
            sel_out[r0:r1] = best_u.to(dtype=torch.uint8)

            if refine_l2:
                v_mag = (
                    v_sel.gather(3, a_mma)
                    .view(bsz, num_k32, 4, 8)
                    .index_select(2, perm_idx)
                    .reshape(bsz, k_pad)[:, :cols]
                )
                num64 = (abs_c.to(torch.float64) * v_mag.to(torch.float64)).sum(dim=1)
                den64 = (v_mag.to(torch.float64) * v_mag.to(torch.float64)).sum(dim=1)
                s_ref = torch.where(den64 > 0.0, (num64 / den64).to(torch.float32), best_s[:, 0])
                scale_out[r0:r1] = s_ref
            else:
                scale_out[r0:r1] = best_s[:, 0]

    return nib_out, sel_out, scale_out


def _torch_u32_to_numpy(t: Any) -> np.ndarray:
    import torch  # noqa: PLC0415

    return t.detach().cpu().view(torch.int32).numpy().view(np.uint32).copy()


def _numpy_u32_to_torch(arr: np.ndarray, device: Any) -> Any:
    import torch  # noqa: PLC0415

    i32 = np.ascontiguousarray(arr, dtype=np.uint32).view(np.int32)
    return torch.from_numpy(i32.copy()).view(torch.uint32).to(device=device)


def pack_lut4_silver_moe_weights(
    nibbles: Any,
    selectors: Any,
    row_scales: Any,
    *,
    device: Any | None = None,
) -> Lut4SilverMoEWeights:
    """Pack logical 3D `[E, N, K]` `(nibbles, selectors, row_scales)` for `lut4_silver` MoE."""
    import torch  # noqa: PLC0415

    dev = (
        torch.device("cuda")
        if (device is None and torch.cuda.is_available())
        else torch.device("cpu" if device is None else device)
    )
    nib_t = torch.as_tensor(nibbles, dtype=torch.uint8, device=dev).contiguous()
    sel_t = torch.as_tensor(selectors, dtype=torch.uint8, device=dev).contiguous()
    rs_t = torch.as_tensor(row_scales, dtype=torch.float32, device=dev).contiguous()

    if nib_t.ndim != 3:
        raise ValueError(f"Expected 3D MoE nibbles [E, N, K], got shape {tuple(nib_t.shape)}")
    num_e, n_rows, k_cols = int(nib_t.shape[0]), int(nib_t.shape[1]), int(nib_t.shape[2])

    if dev.type == "cuda" and is_lut4_silver_cuda_available(min_sm=80):
        ensure_lut4_silver_ops_registered()
        q_nib, q_sel = torch.ops.bitloom.lut4_silver_pack(nib_t, sel_t)
        return Lut4SilverMoEWeights(
            q_nib=q_nib,
            q_sel=q_sel,
            row_scales=rs_t,
            num_experts=num_e,
            out_features=n_rows,
            in_features=k_cols,
        )

    pk = pack_lut4_silver_numpy(
        nib_t.detach().cpu().numpy(),
        sel_t.detach().cpu().numpy(),
        rs_t.detach().cpu().numpy(),
    )
    return Lut4SilverMoEWeights(
        q_nib=_numpy_u32_to_torch(pk.q_nib, dev).contiguous(),
        q_sel=_numpy_u32_to_torch(pk.q_sel, dev).contiguous(),
        row_scales=rs_t,
        num_experts=num_e,
        out_features=n_rows,
        in_features=k_cols,
    )


def lut4_silver_dequant_fp8(weights: Lut4SilverMoEWeights) -> Any:
    """Decode `Lut4SilverMoEWeights` to exact `[E, N, K]` uint8 FP8 E4M3 bytes (CUDA or CPU)."""
    import torch  # noqa: PLC0415

    if weights.q_nib.is_cuda:
        ensure_lut4_silver_ops_registered()
        return torch.ops.bitloom.lut4_silver_dequant_fp8(
            weights.q_nib,
            weights.q_sel,
            int(weights.out_features),
            int(weights.in_features),
        )
    pk = Lut4SilverPack(
        q_nib=_torch_u32_to_numpy(weights.q_nib),
        q_sel=_torch_u32_to_numpy(weights.q_sel),
        row_scale=weights.row_scales.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=int(weights.out_features),
        in_features=int(weights.in_features),
        num_experts=int(weights.num_experts),
    )
    return torch.from_numpy(unpack_lut4_silver_fp8_numpy(pk)).to(device=weights.q_nib.device)


def lut4_silver_dequant_bf16(
    weights: Lut4SilverMoEWeights,
    *,
    apply_row_scale: bool = True,
) -> Any:
    """Decode `Lut4SilverMoEWeights` to BF16 (unit or row-scaled, CUDA or CPU fallback)."""
    import torch  # noqa: PLC0415

    if weights.q_nib.is_cuda:
        ensure_lut4_silver_ops_registered()
        rs = weights.row_scales if apply_row_scale else None
        return torch.ops.bitloom.lut4_silver_dequant_bf16(
            weights.q_nib,
            weights.q_sel,
            rs,
            int(weights.out_features),
            int(weights.in_features),
        )
    pk = Lut4SilverPack(
        q_nib=_torch_u32_to_numpy(weights.q_nib),
        q_sel=_torch_u32_to_numpy(weights.q_sel),
        row_scale=weights.row_scales.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=int(weights.out_features),
        in_features=int(weights.in_features),
        num_experts=int(weights.num_experts),
    )
    w_f32 = unpack_lut4_silver_f32_numpy(pk, apply_row_scale=apply_row_scale)
    return torch.from_numpy(w_f32).to(device=weights.q_nib.device, dtype=torch.bfloat16)


def lut4_silver_moe_build_groups(
    slot_ids: Any,
    num_experts: int,
    num_tokens: int,
    *,
    token_indices: Any | None = None,
    top_k: int = 1,
) -> tuple[Any, Any, Any, Any, Any]:
    """Build CUDA-Graph-safe 5-tensor prebuilt MoE expert groups."""
    import torch  # noqa: PLC0415

    ensure_lut4_silver_ops_registered()
    res = torch.ops.bitloom.lut4_silver_moe_build_groups(
        slot_ids,
        token_indices,
        int(num_experts),
        int(num_tokens),
        int(top_k),
    )
    return (res[0], res[1], res[2], res[3], res[4])


def _lut4_silver_moe_cpu_reference(
    x: Any,
    slot_ids: Any,
    weights: Lut4SilverMoEWeights,
    *,
    top_k: int = 1,
    token_indices: Any | None = None,
    use_pairs_as_tokens: bool = False,
) -> Any:
    """Pure-PyTorch CPU reference grouped MoE GEMM for `Lut4SilverMoEWeights`."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    slots = slot_ids.reshape(-1).to(dtype=torch.long)
    p_len = int(slots.numel())
    y = torch.zeros((p_len, weights.out_features), dtype=torch.float32, device=x.device)
    if p_len == 0 or weights.num_experts == 0:
        return y.to(dtype=torch.bfloat16)

    pk = Lut4SilverPack(
        q_nib=_torch_u32_to_numpy(weights.q_nib),
        q_sel=_torch_u32_to_numpy(weights.q_sel),
        row_scale=weights.row_scales.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=int(weights.out_features),
        in_features=int(weights.in_features),
        num_experts=int(weights.num_experts),
    )
    w_all = torch.from_numpy(unpack_lut4_silver_f32_numpy(pk, apply_row_scale=True)).to(
        device=x.device, dtype=torch.float32
    )
    x_f32 = x.to(dtype=torch.float32)
    eff_tk = 1 if use_pairs_as_tokens else int(top_k)
    if token_indices is not None and not use_pairs_as_tokens:
        tok_all = token_indices.reshape(-1).to(dtype=torch.long, device=x.device)
    else:
        tok_all = torch.div(
            torch.arange(p_len, dtype=torch.long, device=x.device), eff_tk, rounding_mode="floor"
        )

    for eid in range(weights.num_experts):
        p_idx = torch.nonzero(slots == eid, as_tuple=False).squeeze(-1)
        if p_idx.numel() == 0:
            continue
        x_e = x_f32.index_select(0, tok_all.index_select(0, p_idx))
        y.index_copy_(0, p_idx, F.linear(x_e, w_all[eid]))
    return y.to(dtype=torch.bfloat16)


def lut4_silver_moe_grouped_bf16(
    x: Any,
    slot_ids: Any,
    weights: Lut4SilverMoEWeights,
    *,
    top_k: int = 1,
    token_indices: Any | None = None,
    prebuilt_groups: Sequence[Any] | None = None,
    use_pairs_as_tokens: bool = False,
    skip_invalid_zero: bool = False,
    geom_override: int = 0,
    lut_mode: int = DEFAULT_LUT4_BF16_LUT_MODE,
) -> Any:
    """Grouped BF16 Tensor Core MoE GEMM for `lut4_silver` (default `lut_mode=1`, CPU fallback)."""
    import torch  # noqa: PLC0415

    if not x.is_cuda:
        return _lut4_silver_moe_cpu_reference(
            x,
            slot_ids,
            weights,
            top_k=top_k,
            token_indices=token_indices,
            use_pairs_as_tokens=use_pairs_as_tokens,
        )

    ensure_lut4_silver_ops_registered()
    ae = go = sp = eff_st = mc = None
    if prebuilt_groups is not None:
        if len(prebuilt_groups) != 5:
            raise ValueError(f"prebuilt_groups must contain 5 tensors, got {len(prebuilt_groups)}")
        ae, go, sp, st, mc = prebuilt_groups
        eff_st = sp if use_pairs_as_tokens else st
    return torch.ops.bitloom.lut4_silver_moe_gemm(
        x,
        slot_ids,
        weights.q_nib,
        weights.q_sel,
        weights.row_scales,
        1 if use_pairs_as_tokens else int(top_k),
        None if use_pairs_as_tokens else token_indices,
        ae,
        go,
        sp,
        eff_st,
        mc,
        bool(skip_invalid_zero),
        int(geom_override),
        int(lut_mode),
    )


def lut4_silver_moe_grouped_afp8(
    x: Any,
    slot_ids: Any,
    weights: Lut4SilverMoEWeights,
    *,
    x_scale: Any | None = None,
    top_k: int = 1,
    token_indices: Any | None = None,
    prebuilt_groups: Sequence[Any] | None = None,
    use_pairs_as_tokens: bool = False,
    skip_invalid_zero: bool = False,
    geom_override: int = 0,
    lut_mode: int = DEFAULT_LUT4_AFP8_LUT_MODE,
) -> Any:
    """Grouped A-FP8 Tensor Core MoE GEMM for `lut4_silver` (default `lut_mode=0`, CPU fallback)."""
    import torch  # noqa: PLC0415

    if not x.is_cuda:
        return _lut4_silver_moe_cpu_reference(
            x,
            slot_ids,
            weights,
            top_k=top_k,
            token_indices=token_indices,
            use_pairs_as_tokens=use_pairs_as_tokens,
        )

    ensure_lut4_silver_ops_registered()
    ae = go = sp = eff_st = mc = None
    if prebuilt_groups is not None:
        if len(prebuilt_groups) != 5:
            raise ValueError(f"prebuilt_groups must contain 5 tensors, got {len(prebuilt_groups)}")
        ae, go, sp, st, mc = prebuilt_groups
        eff_st = sp if use_pairs_as_tokens else st
    return torch.ops.bitloom.lut4_silver_moe_afp8_gemm(
        x,
        slot_ids,
        weights.q_nib,
        weights.q_sel,
        weights.row_scales,
        x_scale,
        1 if use_pairs_as_tokens else int(top_k),
        None if use_pairs_as_tokens else token_indices,
        ae,
        go,
        sp,
        eff_st,
        mc,
        bool(skip_invalid_zero),
        int(geom_override),
        int(lut_mode),
    )


lut4_silver_moe_gemm = lut4_silver_moe_grouped_bf16
lut4_silver_moe_afp8_gemm = lut4_silver_moe_grouped_afp8

__all__ = [
    "DEFAULT_LUT4_AFP8_LUT_MODE",
    "DEFAULT_LUT4_BF16_LUT_MODE",
    "LUT4_CODEBOOK_BYTES",
    "LUT4_CODEBOOK_SHA256",
    "LUT4_E4M3_B64",
    "LUT4_SILVER_EXTENSION_SPEC",
    "Lut4SilverMoEWeights",
    "Lut4SilverPack",
    "csrc_lut4_silver_dir",
    "ensure_lut4_silver_ops_registered",
    "is_lut4_silver_cuda_available",
    "load_lut4_silver_extension",
    "lut4_silver_dequant_bf16",
    "lut4_silver_dequant_fp8",
    "lut4_silver_moe_afp8_gemm",
    "lut4_silver_moe_build_groups",
    "lut4_silver_moe_gemm",
    "lut4_silver_moe_grouped_afp8",
    "lut4_silver_moe_grouped_bf16",
    "pack_lut4_silver_moe_weights",
    "pack_lut4_silver_numpy",
    "parse_lut4_e4m3_bytes",
    "quantize_lut4_silver_indices_torch",
    "slice_lut4_silver_experts_numpy",
    "slice_lut4_silver_k_numpy",
    "slice_lut4_silver_n_numpy",
    "unpack_lut4_silver_f32_numpy",
    "unpack_lut4_silver_fp8_numpy",
    "unpack_lut4_silver_logical_numpy",
]
