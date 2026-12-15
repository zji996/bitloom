"""Experimental Pre-Swizzled Selectable E4M3 LUT5 packer, unpacker, and CUDA wrappers.

Standalone Gate 2 module isolated from production Format `"0.2"` / `escape_int6`:
- Global 256-byte `16 x 16` positive-normal FP8 E4M3 codebook `V` (0-ULP in FP8 & BF16).
- Pre-swizzled `(N16, K64)` fixed-stride MMA-fragment layout (`g=32` Dense / `g=64` MoE):
    * `q_mag`:  `uint32 [..., num_n16, num_k64, 32, 4]` (128-bit coalesced load per lane)
    * `q_sign`: `uint32 [..., num_n16, num_k64, 32]`    (32-bit coalesced load per lane)
    * `q_sel`:  `uint8  [..., num_n16, num_k64, 8]`     (`g=64`) or `[..., 8, 2]` (`g=32`)
    * `row_scale`: `float32 [..., N]`
- ZERO `input_scale` tensors and ZERO `K=704` padding bytes (`704 = 11 x 64`).
- Cleanly row/expert/K-block sliceable for EP and TP without unpacking.

Avoids top-level `torch` imports so CPU-only workspace gates run without PyTorch.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.schema import (
    LUT5_CODEBOOK_SHA256 as LUT5_CODEBOOK_SHA256,
)
from bitloom_core.schema import (
    LUT5_E4M3_HEX as LUT5_E4M3_HEX,
)

from bitloom_kernels.jit import (
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    get_kernel_extension_spec,
    is_kernel_extension_cuda_available,
    load_prebuilt_extension_so,
)

if TYPE_CHECKING:
    import torch

LUT5_SEL_EXTENSION_SPEC = get_kernel_extension_spec("lut5_sel")

_LOADED_LUT5_SEL_SO_PATH: Path | None = None
_LUT5_SEL_OPS_READY = False
_LUT5_SEL_FAKE_REGISTERED = False


def parse_lut5_e4m3_bytes(hex_str: str = LUT5_E4M3_HEX) -> np.ndarray:
    """Return the `(16, 16)` uint8 positive-normal FP8 E4M3 codebook `V`."""
    raw = bytes.fromhex(hex_str)
    if len(raw) != 256:
        raise ValueError(f"Expected 256 codebook bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(16, 16).copy()


def decode_e4m3_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3FN uint8 bytes to exact float32 values in pure NumPy."""
    arr = np.asarray(u8, dtype=np.uint8)
    sign = np.where((arr & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    exp = ((arr >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mant = (arr & np.uint8(0x07)).astype(np.int32)
    is_nan = (exp == 15) & (mant == 7)
    is_sub = exp == 0
    normal_val = np.ldexp(1.0 + mant.astype(np.float64) / 8.0, exp - 7)
    sub_val = np.ldexp(mant.astype(np.float64) / 8.0, -6)
    mag = np.where(is_sub, sub_val, normal_val).astype(np.float32)
    out = sign * mag
    return np.where(is_nan, np.float32(np.nan), out)


def e4m3_normal_u8_to_bf16_u16(fp8_u8: np.ndarray) -> np.ndarray:
    """Branchless 0-ULP conversion from normal FP8 E4M3 uint8 bytes to BF16 uint16."""
    u = np.asarray(fp8_u8, dtype=np.uint16)
    return (
        (((u & np.uint16(0x7F)) << np.uint16(4)) + np.uint16(0x3C00))
        | ((u & np.uint16(0x80)) << np.uint16(8))
    ).astype(np.uint16)


def csrc_lut5_sel_dir() -> Path:
    """Return the directory containing `lut5_sel` CUDA/C++ extension sources."""
    return csrc_dir_for("lut5_sel")


def is_lut5_sel_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    return is_kernel_extension_cuda_available(
        "lut5_sel",
        loaded_so_path=_LOADED_LUT5_SEL_SO_PATH,
        min_sm=min_sm,
    )


def load_lut5_sel_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled `bitloom::lut5_sel_*` CUDA extension."""
    global _LOADED_LUT5_SEL_SO_PATH
    if _LOADED_LUT5_SEL_SO_PATH is not None and not force_rebuild:
        return _LOADED_LUT5_SEL_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom lut5_sel kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom lut5_sel CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            LUT5_SEL_EXTENSION_SPEC.name,
            target_arch=arch,
            source_dir=csrc_lut5_sel_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_LUT5_SEL_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        LUT5_SEL_EXTENSION_SPEC,
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_LUT5_SEL_SO_PATH = so_path
    return so_path


def ensure_lut5_sel_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure `bitloom::lut5_sel_*` CUDA ops and their FakeTensor impls are registered."""
    global _LUT5_SEL_OPS_READY, _LUT5_SEL_FAKE_REGISTERED
    if _LUT5_SEL_OPS_READY:
        return

    load_lut5_sel_extension(arch=arch, verbose=verbose)

    if not _LUT5_SEL_FAKE_REGISTERED:
        from bitloom_kernels._ops_fake import _register_fake_lut5_sel_ops  # noqa: PLC0415

        _register_fake_lut5_sel_ops()
        _LUT5_SEL_FAKE_REGISTERED = True

    _LUT5_SEL_OPS_READY = True


# ---------------------------------------------------------------------------
# Pure-NumPy Pre-Swizzled Reference Codec (CPU-Safe for Fast Unit Gates)
# ---------------------------------------------------------------------------

# Pre-swizzle lane-to-column mapping within a 32-column half for t in 0..3:
#   nibble 0..3: cols 4*t + {0, 1, 2, 3}
#   nibble 4..7: cols 16 + 4*t + {0, 1, 2, 3}
_HALF_COL_MAP = np.array(
    [
        [4 * t + 0, 4 * t + 1, 4 * t + 2, 4 * t + 3, 16 + 4 * t, 17 + 4 * t, 18 + 4 * t, 19 + 4 * t]
        for t in range(4)
    ],
    dtype=np.int64,
)  # shape (4, 8)
_NIB_SHIFTS = np.arange(8, dtype=np.uint32) * np.uint32(4)
_BIT_SHIFTS = np.arange(8, dtype=np.uint32)


@dataclass(frozen=True)
class Lut5SelPack:
    """Pure-NumPy pre-swizzled representation of 2D `[N, K]` or 3D `[E, N, K]` weights."""

    q_mag: np.ndarray  # uint32 [..., num_n16, num_k64, 32, 4]
    q_sign: np.ndarray  # uint32 [..., num_n16, num_k64, 32]
    q_sel: np.ndarray  # uint8  [..., num_n16, num_k64, 8] (g=64) or [..., 8, 2] (g=32)
    row_scale: np.ndarray  # float32 [..., N]
    out_features: int
    in_features: int
    group_size: int
    num_experts: int | None = None

    @property
    def nbytes(self) -> int:
        return (
            int(self.q_mag.nbytes)
            + int(self.q_sign.nbytes)
            + int(self.q_sel.nbytes)
            + int(self.row_scale.nbytes)
        )

    @property
    def bpw(self) -> float:
        elems = (self.num_experts or 1) * self.out_features * self.in_features
        return (self.nbytes * 8.0) / float(elems) if elems > 0 else 0.0


def pack_lut5_sel_numpy(
    mag_idx: np.ndarray,
    sign_bits: np.ndarray,
    sel_idx: np.ndarray,
    row_scale: np.ndarray,
    *,
    group_size: int = 32,
) -> Lut5SelPack:
    """Pack logical `(mag_idx, sign_bits, sel_idx, row_scale)` into pre-swizzled layout."""
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")

    mag = np.asarray(mag_idx, dtype=np.uint8)
    sgn = np.asarray(sign_bits, dtype=np.uint8)
    sel = np.asarray(sel_idx, dtype=np.uint8)
    rs = np.asarray(row_scale, dtype=np.float32)

    if mag.ndim not in (2, 3):
        raise ValueError(f"mag_idx must be 2D or 3D, got shape {mag.shape}")
    if sgn.shape != mag.shape:
        raise ValueError(f"sign_bits shape {sgn.shape} != mag_idx shape {mag.shape}")

    is_3d = mag.ndim == 3
    if not is_3d:
        mag = mag[None, :, :]
        sgn = sgn[None, :, :]
        sel = sel[None, :, :]
        rs_b = rs[None, :]
    else:
        rs_b = rs

    b_sz, n_rows, k_cols = mag.shape
    num_groups_exp = (k_cols + group_size - 1) // group_size
    if sel.shape != (b_sz, n_rows, num_groups_exp):
        raise ValueError(f"sel_idx shape {sel.shape} != expected {(b_sz, n_rows, num_groups_exp)}")
    if rs_b.shape != (b_sz, n_rows):
        raise ValueError(f"row_scale shape {rs.shape} incompatible with {(b_sz, n_rows)}")

    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    g_pad = k_pad // group_size

    mag_p = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sgn_p = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sel_p = np.zeros((b_sz, n_pad, g_pad), dtype=np.uint8)
    mag_p[:, :n_rows, :k_cols] = mag & np.uint8(0x0F)
    sgn_p[:, :n_rows, :k_cols] = sgn & np.uint8(0x01)
    sel_p[:, :n_rows, :num_groups_exp] = sel & np.uint8(0x0F)

    # Reshape into [B, num_n16, 2(half_row), 8(g), num_k64, 2(half_k32), 32].
    # Gather into [..., 4(t), 8(nib)] -> transpose [B, N16, K64, 8(g), 4(t), 2(hk), 2(hr), 8].
    m_t = mag_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    s_t = sgn_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    m_g = np.take(m_t, _HALF_COL_MAP, axis=-1)
    s_g = np.take(s_t, _HALF_COL_MAP, axis=-1)
    m_g = np.transpose(m_g, (0, 1, 4, 3, 6, 5, 2, 7)).astype(np.uint32)
    s_g = np.transpose(s_g, (0, 1, 4, 3, 6, 5, 2, 7)).astype(np.uint32)

    # Pack 8 nibbles -> uint32 and 8 sign bits -> uint8; flatten (hk, hr) -> (w.x..w.w).
    m_words = np.sum(m_g << _NIB_SHIFTS, axis=-1, dtype=np.uint32)  # [B, N16, K64, 8, 4, 2, 2]
    s_bytes = np.sum(s_g << _BIT_SHIFTS, axis=-1, dtype=np.uint32)
    q_mag = np.ascontiguousarray(m_words.reshape(b_sz, num_n16, num_k64, 32, 4))
    s_flat = s_bytes.reshape(b_sz, num_n16, num_k64, 32, 4)
    q_sign = np.ascontiguousarray(
        s_flat[..., 0]
        | (s_flat[..., 1] << np.uint32(8))
        | (s_flat[..., 2] << np.uint32(16))
        | (s_flat[..., 3] << np.uint32(24))
    )

    if group_size == 64:
        sel_t = sel_p.reshape(b_sz, num_n16, 2, 8, num_k64)
        sel_t = np.transpose(sel_t, (0, 1, 4, 3, 2))  # [B, N16, K64, 8(g), 2(hr)]
        q_sel = np.ascontiguousarray(
            (sel_t[..., 0] | (sel_t[..., 1] << np.uint8(4))).astype(np.uint8)
        )
    else:
        sel_t = sel_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2)
        sel_t = np.transpose(sel_t, (0, 1, 4, 3, 5, 2))  # [B, N16, K64, 8(g), 2(hk), 2(hr)]
        q_sel = np.ascontiguousarray(
            (sel_t[..., 0] | (sel_t[..., 1] << np.uint8(4))).astype(np.uint8)
        )

    if not is_3d:
        q_mag = q_mag[0]
        q_sign = q_sign[0]
        q_sel = q_sel[0]

    return Lut5SelPack(
        q_mag=q_mag,
        q_sign=q_sign,
        q_sel=q_sel,
        row_scale=np.ascontiguousarray(rs),
        out_features=int(n_rows),
        in_features=int(k_cols),
        group_size=int(group_size),
        num_experts=int(b_sz) if is_3d else None,
    )


def unpack_lut5_sel_fp8_numpy(pack: Lut5SelPack) -> np.ndarray:
    """Decode pre-swizzled `Lut5SelPack` back to exact `[..., N, K]` uint8 FP8 E4M3 bytes."""
    v_u8 = parse_lut5_e4m3_bytes()
    is_3d = pack.num_experts is not None
    q_mag = pack.q_mag if is_3d else pack.q_mag[None, ...]
    q_sign = pack.q_sign if is_3d else pack.q_sign[None, ...]
    q_sel = pack.q_sel if is_3d else pack.q_sel[None, ...]

    b_sz, num_n16, num_k64, _, _ = q_mag.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    out = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)

    m_5d = q_mag.reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2)
    s_5d = q_sign.reshape(b_sz, num_n16, num_k64, 8, 4)

    for hk in range(2):
        for hr in range(2):
            w_idx = hk * 2 + hr
            m_w = m_5d[..., hk, hr]  # [B, N16, K64, 8(g), 4(t)]
            s_b = (s_5d >> np.uint32(w_idx * 8)) & np.uint32(0xFF)
            if pack.group_size == 64:
                sp = q_sel  # [B, N16, K64, 8]
            else:
                sp = q_sel[..., hk]  # [B, N16, K64, 8]
            u = ((sp >> np.uint8(hr * 4)) & np.uint8(0x0F))[..., None]  # [B, N16, K64, 8, 1]

            for nib in range(8):
                a = ((m_w >> np.uint32(nib * 4)) & np.uint32(0x0F)).astype(np.int64)
                sg = (((s_b >> np.uint32(nib)) & np.uint32(1)) << np.uint32(7)).astype(np.uint8)
                fp8 = v_u8[u, a] | sg  # [B, N16, K64, 8(g), 4(t)]
                for t in range(4):
                    col_in_32 = int(_HALF_COL_MAP[t, nib])
                    k_idxs = np.arange(num_k64) * 64 + hk * 32 + col_in_32
                    for g in range(8):
                        n_idxs = np.arange(num_n16) * 16 + hr * 8 + g
                        out[:, n_idxs[:, None], k_idxs[None, :]] = fp8[:, :, :, g, t]

    trimmed = out[:, : pack.out_features, : pack.in_features]
    return np.ascontiguousarray(trimmed if is_3d else trimmed[0])


def unpack_lut5_sel_f32_numpy(pack: Lut5SelPack, *, apply_row_scale: bool = True) -> np.ndarray:
    """Decode pre-swizzled `Lut5SelPack` to exact float32 (optionally multiplied by `row_scale`)."""
    fp8_u8 = unpack_lut5_sel_fp8_numpy(pack)
    vals = decode_e4m3_u8_to_f32(fp8_u8)
    if apply_row_scale:
        vals = vals * pack.row_scale[..., None]
    return vals


def slice_lut5_sel_n_numpy(pack: Lut5SelPack, n_start: int, n_end: int) -> Lut5SelPack:
    """Zero-unpack TP row slice along `N` (requires `n_start % 16 == 0`)."""
    if n_start < 0 or n_end > pack.out_features or n_start >= n_end or (n_start % 16) != 0:
        raise ValueError(f"Invalid N16-aligned slice [{n_start}:{n_end}] for N={pack.out_features}")
    nb0 = n_start // 16
    nb1 = (n_end - n_start + 15) // 16 + nb0
    if pack.num_experts is not None:
        return Lut5SelPack(
            q_mag=np.ascontiguousarray(pack.q_mag[:, nb0:nb1]),
            q_sign=np.ascontiguousarray(pack.q_sign[:, nb0:nb1]),
            q_sel=np.ascontiguousarray(pack.q_sel[:, nb0:nb1]),
            row_scale=np.ascontiguousarray(pack.row_scale[:, n_start:n_end]),
            out_features=n_end - n_start,
            in_features=pack.in_features,
            group_size=pack.group_size,
            num_experts=pack.num_experts,
        )
    return Lut5SelPack(
        q_mag=np.ascontiguousarray(pack.q_mag[nb0:nb1]),
        q_sign=np.ascontiguousarray(pack.q_sign[nb0:nb1]),
        q_sel=np.ascontiguousarray(pack.q_sel[nb0:nb1]),
        row_scale=np.ascontiguousarray(pack.row_scale[n_start:n_end]),
        out_features=n_end - n_start,
        in_features=pack.in_features,
        group_size=pack.group_size,
        num_experts=None,
    )


def unpack_lut5_sel_logical_numpy(
    pack: Lut5SelPack,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact logical `(mag_idx, sign_bits, sel_idx)` uint8 arrays from `Lut5SelPack`."""
    is_3d = pack.num_experts is not None
    q_mag = pack.q_mag if is_3d else pack.q_mag[None, ...]
    q_sign = pack.q_sign if is_3d else pack.q_sign[None, ...]
    q_sel = pack.q_sel if is_3d else pack.q_sel[None, ...]

    b_sz, num_n16, num_k64, _, _ = q_mag.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    num_groups = (pack.in_features + pack.group_size - 1) // pack.group_size
    g_pad = k_pad // pack.group_size

    mag_out = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sgn_out = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sel_out = np.zeros((b_sz, n_pad, g_pad), dtype=np.uint8)

    m_5d = q_mag.reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2)
    s_5d = q_sign.reshape(b_sz, num_n16, num_k64, 8, 4)

    for hk in range(2):
        for hr in range(2):
            w_idx = hk * 2 + hr
            m_w = m_5d[..., hk, hr]
            s_b = (s_5d >> np.uint32(w_idx * 8)) & np.uint32(0xFF)
            for nib in range(8):
                a = ((m_w >> np.uint32(nib * 4)) & np.uint32(0x0F)).astype(np.uint8)
                sg = ((s_b >> np.uint32(nib)) & np.uint32(1)).astype(np.uint8)
                for t in range(4):
                    col_in_32 = int(_HALF_COL_MAP[t, nib])
                    k_idxs = np.arange(num_k64) * 64 + hk * 32 + col_in_32
                    for g in range(8):
                        n_idxs = np.arange(num_n16) * 16 + hr * 8 + g
                        mag_out[:, n_idxs[:, None], k_idxs[None, :]] = a[:, :, :, g, t]
                        sgn_out[:, n_idxs[:, None], k_idxs[None, :]] = sg[:, :, :, g, t]

    if pack.group_size == 64:
        for hr in range(2):
            u = ((q_sel >> np.uint8(hr * 4)) & np.uint8(0x0F)).astype(np.uint8)
            for g in range(8):
                n_idxs = np.arange(num_n16) * 16 + hr * 8 + g
                sel_out[:, n_idxs, :] = u[:, :, :, g]
    else:
        for hk in range(2):
            for hr in range(2):
                u = ((q_sel[..., hk] >> np.uint8(hr * 4)) & np.uint8(0x0F)).astype(np.uint8)
                g_idxs = np.arange(num_k64) * 2 + hk
                for g in range(8):
                    n_idxs = np.arange(num_n16) * 16 + hr * 8 + g
                    sel_out[:, n_idxs[:, None], g_idxs[None, :]] = u[:, :, :, g]

    mag_t = np.ascontiguousarray(mag_out[:, : pack.out_features, : pack.in_features])
    sgn_t = np.ascontiguousarray(sgn_out[:, : pack.out_features, : pack.in_features])
    sel_t = np.ascontiguousarray(sel_out[:, : pack.out_features, :num_groups])
    if not is_3d:
        return mag_t[0], sgn_t[0], sel_t[0]
    return mag_t, sgn_t, sel_t


def slice_lut5_sel_k_numpy(pack: Lut5SelPack, k_start: int, k_end: int) -> Lut5SelPack:
    """Slice `Lut5SelPack` along `K`: zero-unpack on K64 alignment, 0-ULP repack on K32."""
    if k_start < 0 or k_end > pack.in_features or k_start >= k_end:
        raise ValueError(f"Invalid K slice [{k_start}:{k_end}] for K={pack.in_features}")
    k_count = k_end - k_start
    if (k_start % 64) == 0 and ((k_count % 64) == 0 or k_end == pack.in_features):
        kb0 = k_start // 64
        kb1 = kb0 + (k_count + 63) // 64
        if pack.num_experts is not None:
            return Lut5SelPack(
                q_mag=np.ascontiguousarray(pack.q_mag[:, :, kb0:kb1]),
                q_sign=np.ascontiguousarray(pack.q_sign[:, :, kb0:kb1]),
                q_sel=np.ascontiguousarray(pack.q_sel[:, :, kb0:kb1]),
                row_scale=np.ascontiguousarray(pack.row_scale.copy()),
                out_features=pack.out_features,
                in_features=k_count,
                group_size=pack.group_size,
                num_experts=pack.num_experts,
            )
        return Lut5SelPack(
            q_mag=np.ascontiguousarray(pack.q_mag[:, kb0:kb1]),
            q_sign=np.ascontiguousarray(pack.q_sign[:, kb0:kb1]),
            q_sel=np.ascontiguousarray(pack.q_sel[:, kb0:kb1]),
            row_scale=np.ascontiguousarray(pack.row_scale.copy()),
            out_features=pack.out_features,
            in_features=k_count,
            group_size=pack.group_size,
            num_experts=None,
        )

    # Unaligned K64 fallback: extract logical streams and repack at exact 0-ULP granularity.
    mag, sgn, sel = unpack_lut5_sel_logical_numpy(pack)
    eff_group = pack.group_size
    if (k_start % eff_group) != 0 and eff_group == 64 and (k_start % 32) == 0:
        # Expanding g=64 selectors to g=32 by duplicating each selector is 0-ULP bit-exact.
        sel = np.repeat(sel, 2, axis=-1)[..., : (pack.in_features + 31) // 32]
        eff_group = 32
    if (k_start % eff_group) != 0:
        raise ValueError(
            f"Unaligned LUT5 K slice [{k_start}:{k_end}] is not divisible by 32 "
            f"(group_size={pack.group_size})"
        )
    g0 = k_start // eff_group
    g1 = (k_end + eff_group - 1) // eff_group
    return pack_lut5_sel_numpy(
        mag[..., k_start:k_end],
        sgn[..., k_start:k_end],
        sel[..., g0:g1],
        pack.row_scale.copy(),
        group_size=eff_group,
    )


def slice_lut5_sel_experts_numpy(pack: Lut5SelPack, e_start: int, e_end: int) -> Lut5SelPack:
    """Zero-unpack EP expert slice along `E`."""
    if pack.num_experts is None:
        raise ValueError("slice_lut5_sel_experts_numpy requires a 3D MoE Lut5SelPack")
    if e_start < 0 or e_end > pack.num_experts or e_start >= e_end:
        raise ValueError(f"Invalid expert slice [{e_start}:{e_end}] for E={pack.num_experts}")
    return Lut5SelPack(
        q_mag=np.ascontiguousarray(pack.q_mag[e_start:e_end]),
        q_sign=np.ascontiguousarray(pack.q_sign[e_start:e_end]),
        q_sel=np.ascontiguousarray(pack.q_sel[e_start:e_end]),
        row_scale=np.ascontiguousarray(pack.row_scale[e_start:e_end]),
        out_features=pack.out_features,
        in_features=pack.in_features,
        group_size=pack.group_size,
        num_experts=e_end - e_start,
    )


# ---------------------------------------------------------------------------
# GPU Containers, Offline Pre-Swizzle Packers & CUDA Op Wrappers
# ---------------------------------------------------------------------------


@dataclass
class Lut5SelWeight:
    """GPU-resident pre-swizzled Dense `Selectable E4M3 LUT5` weight (`ZERO input_scales`)."""

    q_mag: torch.Tensor
    q_sign: torch.Tensor
    q_sel: torch.Tensor
    row_scale: torch.Tensor
    out_features: int
    in_features: int
    group_size: int = 32

    @property
    def nbytes(self) -> int:
        return (
            int(self.q_mag.numel() * self.q_mag.element_size())
            + int(self.q_sign.numel() * self.q_sign.element_size())
            + int(self.q_sel.numel() * self.q_sel.element_size())
            + int(self.row_scale.numel() * self.row_scale.element_size())
        )

    @property
    def bpw(self) -> float:
        return (self.nbytes * 8.0) / float(self.out_features * self.in_features)


@dataclass
class Lut5SelMoEWeights:
    """GPU-resident pre-swizzled 3D MoE `Selectable E4M3 LUT5` weights (`ZERO input_scales`)."""

    q_mag: torch.Tensor
    q_sign: torch.Tensor
    q_sel: torch.Tensor
    row_scales: torch.Tensor
    num_experts: int
    out_features: int
    in_features: int
    group_size: int = 64

    @property
    def nbytes(self) -> int:
        return (
            int(self.q_mag.numel() * self.q_mag.element_size())
            + int(self.q_sign.numel() * self.q_sign.element_size())
            + int(self.q_sel.numel() * self.q_sel.element_size())
            + int(self.row_scales.numel() * self.row_scales.element_size())
        )

    @property
    def bpw(self) -> float:
        elems = self.num_experts * self.out_features * self.in_features
        return (self.nbytes * 8.0) / float(elems) if elems > 0 else 0.0


def quantize_lut5_sel_indices_torch(
    weight: Any,
    *,
    group_size: int = 32,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 5,
    chunk_rows: int = 256,
) -> tuple[Any, Any, Any, Any]:
    """Quantize a 2D `[N, K]` tensor (NO-SINQ) into `(mag_u8, sign_u8, sel_u8, row_scale_f32)`."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    v_f32 = decode_e4m3_u8_to_f32(parse_lut5_e4m3_bytes())
    v_t = torch.from_numpy(v_f32).to(device=dev, dtype=torch.float32).contiguous()
    h_t = (0.5 * (v_t[:, 1:] + v_t[:, :-1])).contiguous()

    with torch.no_grad():
        w_f32 = weight.to(dtype=torch.float32)
        abs_w = w_f32.abs()
        pad_k = (group_size - (cols % group_size)) % group_size
        k_pad = cols + pad_k
        num_groups = k_pad // group_size
        row_rms = abs_w.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-20) / 16.0
        j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max)]

        mag_out = torch.empty((rows, cols), dtype=torch.uint8, device=dev)
        sign_out = (w_f32 < 0).to(dtype=torch.uint8)
        sel_out = torch.empty((rows, num_groups), dtype=torch.uint8, device=dev)
        scale_out = torch.empty((rows,), dtype=torch.float32, device=dev)

        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            bsz = r1 - r0
            abs_c = abs_w[r0:r1]
            r_c = row_rms[r0:r1]
            abs_pad = F.pad(abs_c, (0, pad_k), value=0.0) if pad_k > 0 else abs_c

            best_loss = torch.full((bsz, 1), float("inf"), dtype=torch.float32, device=dev)
            best_u = torch.zeros((bsz, num_groups), dtype=torch.int64, device=dev)
            best_s = torch.ones((bsz, 1), dtype=torch.float32, device=dev)

            for mult in j_exps:
                s = r_c * mult
                z_flat = (abs_pad / s).reshape(1, -1).expand(16, -1).contiguous()
                idx = torch.searchsorted(h_t, z_flat)
                q = v_t.gather(1, idx).view(16, bsz, k_pad) * s.unsqueeze(0)
                e = (
                    (q - abs_pad.unsqueeze(0))
                    .square()
                    .view(16, bsz, num_groups, group_size)
                    .sum(-1)
                )
                min_e, arg_u = e.min(dim=0)
                loss = min_e.sum(dim=1, keepdim=True)
                better = loss < best_loss
                best_loss = torch.where(better, loss, best_loss)
                best_s = torch.where(better, s, best_s)
                best_u = torch.where(better, arg_u, best_u)

            h_sel = h_t[best_u]
            v_sel = v_t[best_u]
            z_best = (abs_pad / best_s).view(bsz, num_groups, group_size).contiguous()
            a_best = torch.searchsorted(h_sel, z_best)
            mag_out[r0:r1] = a_best.view(bsz, k_pad)[:, :cols].to(dtype=torch.uint8)
            sel_out[r0:r1] = best_u.to(dtype=torch.uint8)

            if refine_l2:
                v_mag = v_sel.gather(2, a_best).view(bsz, k_pad)[:, :cols]
                num64 = (abs_c.to(torch.float64) * v_mag.to(torch.float64)).sum(dim=1)
                den64 = (v_mag.to(torch.float64) * v_mag.to(torch.float64)).sum(dim=1)
                s_ref = torch.where(den64 > 0.0, (num64 / den64).to(torch.float32), best_s[:, 0])
                scale_out[r0:r1] = s_ref
            else:
                scale_out[r0:r1] = best_s[:, 0]

    return mag_out, sign_out, sel_out, scale_out


def pack_lut5_sel_weight(
    mag_idx: Any,
    sign_bits: Any,
    sel_idx: Any,
    row_scale: Any,
    *,
    group_size: int = 32,
    device: Any | None = None,
) -> Lut5SelWeight:
    """Pack logical 2D `(mag_idx, sign_bits, sel_idx, row_scale)` into GPU `Lut5SelWeight`."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    dev = torch.device("cuda") if device is None else torch.device(device)
    mag_t = torch.as_tensor(mag_idx, dtype=torch.uint8, device=dev).contiguous()
    sgn_t = torch.as_tensor(sign_bits, dtype=torch.uint8, device=dev).contiguous()
    sel_t = torch.as_tensor(sel_idx, dtype=torch.uint8, device=dev).contiguous()
    rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=dev).contiguous()

    n_rows, k_cols = int(mag_t.shape[0]), int(mag_t.shape[1])
    q_mag, q_sign, q_sel = torch.ops.bitloom.lut5_sel_pack(mag_t, sgn_t, sel_t, int(group_size))
    return Lut5SelWeight(
        q_mag=q_mag,
        q_sign=q_sign,
        q_sel=q_sel,
        row_scale=rs_t,
        out_features=n_rows,
        in_features=k_cols,
        group_size=int(group_size),
    )


def pack_lut5_sel_moe_weights(
    mag_idx: Any,
    sign_bits: Any,
    sel_idx: Any,
    row_scales: Any,
    *,
    group_size: int = 64,
    device: Any | None = None,
) -> Lut5SelMoEWeights:
    """Pack logical 3D `[E, N, K]` `(mag_idx, sign_bits, sel_idx, row_scales)` for GPU MoE."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    dev = torch.device("cuda") if device is None else torch.device(device)
    mag_t = torch.as_tensor(mag_idx, dtype=torch.uint8, device=dev).contiguous()
    sgn_t = torch.as_tensor(sign_bits, dtype=torch.uint8, device=dev).contiguous()
    sel_t = torch.as_tensor(sel_idx, dtype=torch.uint8, device=dev).contiguous()
    rs_t = torch.as_tensor(row_scales, dtype=torch.float32, device=dev).contiguous()

    num_e, n_rows, k_cols = int(mag_t.shape[0]), int(mag_t.shape[1]), int(mag_t.shape[2])
    q_mag, q_sign, q_sel = torch.ops.bitloom.lut5_sel_pack(mag_t, sgn_t, sel_t, int(group_size))
    return Lut5SelMoEWeights(
        q_mag=q_mag,
        q_sign=q_sign,
        q_sel=q_sel,
        row_scales=rs_t,
        num_experts=num_e,
        out_features=n_rows,
        in_features=k_cols,
        group_size=int(group_size),
    )


def lut5_sel_dequant_fp8(weight: Lut5SelWeight | Lut5SelMoEWeights) -> Any:
    """Decode GPU `Lut5SelWeight` or `Lut5SelMoEWeights` to exact `[..., N, K]` FP8 E4M3 uint8."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    return torch.ops.bitloom.lut5_sel_dequant_fp8(
        weight.q_mag,
        weight.q_sign,
        weight.q_sel,
        int(weight.out_features),
        int(weight.in_features),
        int(weight.group_size),
    )


def lut5_sel_dequant_bf16(
    weight: Lut5SelWeight | Lut5SelMoEWeights,
    *,
    apply_row_scale: bool = True,
) -> Any:
    """Decode GPU `Lut5SelWeight` or `Lut5SelMoEWeights` to BF16 (unit or row-scaled)."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    rs = None
    if apply_row_scale:
        rs = weight.row_scale if isinstance(weight, Lut5SelWeight) else weight.row_scales
    return torch.ops.bitloom.lut5_sel_dequant_bf16(
        weight.q_mag,
        weight.q_sign,
        weight.q_sel,
        rs,
        int(weight.out_features),
        int(weight.in_features),
        int(weight.group_size),
    )


def lut5_sel_gemm(
    x: Any,
    weight: Lut5SelWeight,
    *,
    lut_mode: int = 0,
) -> Any:
    """Fused WxA16 BF16 GEMM (`Y = X @ W^T`) for pre-swizzled `Selectable E4M3 LUT5`."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    return torch.ops.bitloom.lut5_sel_gemm(
        x,
        weight.q_mag,
        weight.q_sign,
        weight.q_sel,
        weight.row_scale,
        int(weight.group_size),
        int(lut_mode),
    )


def lut5_sel_afp8_gemm(
    x: Any,
    weight: Lut5SelWeight,
    *,
    x_scale: Any | None = None,
    lut_mode: int = 0,
) -> Any:
    """Direct-register A-FP8 E4M3 Prefill TC GEMM (`m16n8k32`, zero-stack SM<89 emulation)."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    return torch.ops.bitloom.lut5_sel_afp8_gemm(
        x,
        weight.q_mag,
        weight.q_sign,
        weight.q_sel,
        weight.row_scale,
        x_scale,
        int(weight.group_size),
        int(lut_mode),
    )


def lut5_sel_moe_build_groups(
    slot_ids: Any,
    num_experts: int,
    num_tokens: int,
    *,
    token_indices: Any | None = None,
    top_k: int = 1,
) -> tuple[Any, Any, Any, Any, Any]:
    """Build CUDA-Graph-safe 5-tensor prebuilt MoE expert groups."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    res = torch.ops.bitloom.lut5_sel_moe_build_groups(
        slot_ids,
        token_indices,
        int(num_experts),
        int(num_tokens),
        int(top_k),
    )
    return (res[0], res[1], res[2], res[3], res[4])


def lut5_sel_moe_gemm(
    x: Any,
    slot_ids: Any,
    weights: Lut5SelMoEWeights,
    *,
    top_k: int = 1,
    token_indices: Any | None = None,
    prebuilt_groups: Sequence[Any] | None = None,
    use_pairs_as_tokens: bool = False,
    skip_invalid_zero: bool = False,
    geom_override: int = 0,
    lut_mode: int = 0,
) -> Any:
    """Grouped BF16 Tensor Core MoE GEMM for pre-swizzled `Selectable E4M3 LUT5`."""
    import torch  # noqa: PLC0415

    ensure_lut5_sel_ops_registered()
    ae = go = sp = eff_st = mc = None
    if prebuilt_groups is not None:
        if len(prebuilt_groups) != 5:
            raise ValueError(f"prebuilt_groups must contain 5 tensors, got {len(prebuilt_groups)}")
        ae, go, sp, st, mc = prebuilt_groups
        eff_st = sp if use_pairs_as_tokens else st
    return torch.ops.bitloom.lut5_sel_moe_gemm(
        x,
        slot_ids,
        weights.q_mag,
        weights.q_sign,
        weights.q_sel,
        weights.row_scales,
        int(weights.group_size),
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
