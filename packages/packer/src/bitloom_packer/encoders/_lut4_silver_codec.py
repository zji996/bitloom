"""Format v3 (`format_version="0.3"`) Fixed-Width MoE Silver (`lut4_silver`) checkpoint packer.

Implements BitLoom Silver as a dedicated MoE-routed-expert fixed-width tier (`4.34375 bpw`
payload + selector, `556 B / N16xK64` tile, `NO_SINQ`, zero `K=704` pad, zero `input_scale`):
- Routed MoE backbone experts: `lut4_silver` (`64-Profile Shared-Selector E4M3 LUT4`,
  `q_nib` 512 B + `q_sel` 44 B = `11 x uint32` + FP32 `row_scale`).
- Super Experts (`m <= 4` per MoE layer): calibration-free sensitivity probe, lossless BF16.
- 2D Dense linear layers & Shared MLP projections: preserved at `lut5_sel` Gold (`g=32`,
  `NO_SINQ`) so shared attention/MLP accuracy is never degraded.
- Throat layers (`embed_tokens`, `lm_head`, `mtp.*`/`assistant.*`/`dflash*` draft heads):
  0-ULP lossless `bitmap_bf16` (`k_group=256`).
- Pure-dense model guard (fail-closed): rejects checkpoints with zero routed MoE experts and
  directs callers to `bitloom pack-gold`.
"""

from __future__ import annotations

import base64
import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from bitloom_core.schema import (
    LUT4_CODEBOOK_SHA256,
    LUT4_E4M3_B64,
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
    TENSOR_SUFFIX_LUT4_SEL,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    FormatPrimitive,
    SuperExpertPolicy,
)

from bitloom_packer.encoders._moe_ckpt_routing import (
    _extract_bf16_as_f32_numpy,
    _is_torch_tensor,
    _tensor_shape_2d,
    _tensor_shape_3d,
    resolve_super_expert_ids,
)
from bitloom_packer.encoders.checkpoint import (
    _safe_round,
    _torch_u32_to_numpy,
)
from bitloom_packer.encoders.lut5_sel_ckpt import quantize_and_pack_lut5_2d

_HALF_COL_MAP = np.array(
    [
        [4 * t + 0, 4 * t + 1, 4 * t + 2, 4 * t + 3, 16 + 4 * t, 17 + 4 * t, 18 + 4 * t, 19 + 4 * t]
        for t in range(4)
    ],
    dtype=np.int64,
)
_NIB_SHIFTS = np.arange(8, dtype=np.uint32) * np.uint32(4)
_MMA_CHUNK_PERM = (0, 2, 1, 3)


def parse_lut4_codebook_u8(b64_str: str = LUT4_E4M3_B64) -> np.ndarray:
    """Decode and SHA-256-verify the 512-byte `(64, 8)` positive-normal FP8 E4M3 codebook."""
    raw = base64.b64decode(b64_str)
    if len(raw) != 512:
        raise ValueError(f"Expected 512 codebook bytes, got {len(raw)}")
    digest = hashlib.sha256(raw).hexdigest()
    if b64_str == LUT4_E4M3_B64 and digest != LUT4_CODEBOOK_SHA256:
        raise AssertionError(
            f"LUT4 codebook SHA-256 mismatch: got {digest}, expected {LUT4_CODEBOOK_SHA256}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(64, 8).copy()


def _decode_e4m3_u8_to_f32_np(u8: np.ndarray) -> np.ndarray:
    arr = np.asarray(u8, dtype=np.uint8)
    sign = np.where((arr & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    exp = ((arr >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mant = (arr & np.uint8(0x07)).astype(np.int32)
    normal_val = np.ldexp(1.0 + mant.astype(np.float64) / 8.0, exp - 7)
    sub_val = np.ldexp(mant.astype(np.float64) / 8.0, -6)
    mag = np.where(exp == 0, sub_val, normal_val).astype(np.float32)
    return (sign * mag).astype(np.float32)


def _lut4_codebook_f32() -> tuple[np.ndarray, np.ndarray]:
    """Return `(V_f32 [64, 8], H_f32 [64, 7])` positive-normal E4M3 codebook and midpoints."""
    v_f32 = _decode_e4m3_u8_to_f32_np(parse_lut4_codebook_u8())
    h_f32 = (0.5 * (v_f32[:, 1:] + v_f32[:, :-1])).astype(np.float32)
    return v_f32, h_f32


def pack_lut4_silver_arrays_numpy(
    nibbles: np.ndarray,
    selectors: np.ndarray,
    row_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-swizzle 2D or 3D `(nibbles, selectors, row_scale)` into `(q_nib, q_sel, row_scale)`.

    Produces exact `556 B / N16xK64` physical streams (`q_nib`: 512 B, `q_sel`: 44 B = `11 x u32`)
    with zero `K=704` padding waste (`704 = 11 x 64`).
    """
    nib = np.asarray(nibbles, dtype=np.uint8)
    sel = np.asarray(selectors, dtype=np.uint8)
    rs = np.ascontiguousarray(row_scale, dtype=np.float32)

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
        raise ValueError(f"row_scale shape {rs.shape} != expected {(b_sz, n_rows)}")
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

    n_t = nib_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    n_g = np.take(n_t, _HALF_COL_MAP, axis=-1)
    n_g = np.transpose(n_g, (0, 1, 4, 3, 6, 5, 2, 7)).astype(np.uint32)
    n_words = np.sum(n_g << _NIB_SHIFTS, axis=-1, dtype=np.uint32)
    q_nib = np.ascontiguousarray(n_words.reshape(b_sz, num_n16, num_k64, 32, 4), dtype=np.uint32)

    s_t = sel_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 2).astype(np.uint32)
    s_t = np.transpose(s_t, (0, 1, 4, 3, 5, 2, 6))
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
    q_sel = np.ascontiguousarray(q_sel, dtype=np.uint32)

    if not is_3d:
        q_nib = q_nib[0]
        q_sel = q_sel[0]
    return q_nib, q_sel, rs


def unpack_lut4_silver_arrays_numpy(
    q_nib: np.ndarray,
    q_sel: np.ndarray,
    row_scale: np.ndarray,
    *,
    out_features: int,
    in_features: int,
    apply_row_scale: bool = True,
) -> np.ndarray:
    """Deserialize pre-swizzled `(q_nib, q_sel, row_scale)` back to exact float32 weights."""
    v_u8 = parse_lut4_codebook_u8()
    q_nib_a = np.asarray(q_nib, dtype=np.uint32)
    q_sel_a = np.asarray(q_sel, dtype=np.uint32)
    rs_a = np.asarray(row_scale, dtype=np.float32)

    is_3d = q_nib_a.ndim == 5
    if not is_3d:
        q_nib_a = q_nib_a[None, ...]
        q_sel_a = q_sel_a[None, ...]
        rs_b = rs_a[None, ...]
    else:
        rs_b = rs_a

    b_sz, num_n16, num_k64, _, _ = q_nib_a.shape
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64

    p32 = q_sel_a[..., 0:8]
    p8_lo = q_sel_a[..., 8]
    p8_hi = q_sel_a[..., 9]
    hw = q_sel_a[..., 10]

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

    words = q_nib_a.reshape(b_sz, num_n16, num_k64, 8, 4, 4)
    nibs = ((words[..., None] >> _NIB_SHIFTS) & np.uint32(0xF)).astype(np.uint8)
    mag = (nibs & np.uint8(0x7)).astype(np.int64)
    sgn = ((nibs & np.uint8(0x8)) << np.uint8(4)).astype(np.uint8)
    u_exp = np.broadcast_to(u_lane[..., None], mag.shape).astype(np.int64)
    fp8_swz = (v_u8[u_exp, mag] | sgn).reshape(b_sz, num_n16, num_k64, 8, 4, 2, 2, 8)

    fp8_tr = np.transpose(fp8_swz, (0, 1, 6, 3, 2, 5, 4, 7))
    out = np.empty((b_sz, num_n16, 2, 8, num_k64, 2, 32), dtype=np.uint8)
    for t_idx in range(4):
        out[..., _HALF_COL_MAP[t_idx]] = fp8_tr[..., t_idx, :]
    fp8 = out.reshape(b_sz, n_pad, k_pad)[:, :out_features, :in_features]
    vals = _decode_e4m3_u8_to_f32_np(fp8)
    if apply_row_scale:
        vals = vals * rs_b[..., None]
    vals = vals.astype(np.float32)
    return vals if is_3d else vals[0]


def quantize_lut4_silver_numpy(
    weight_2d: np.ndarray,
    *,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 10,
    chunk_rows: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-NumPy NO-SINQ `lut4_shared11` quantizer with 1-step L2 row-scale refinement."""
    w_f32 = np.asarray(weight_2d, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w_f32.shape}")
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    v_np, h_np = _lut4_codebook_f32()

    pad_k = (32 - (cols % 32)) % 32
    k_pad = cols + pad_k
    num_k32 = k_pad // 32

    mask_pad = (
        np.concatenate([np.ones((cols,), dtype=np.float32), np.zeros((pad_k,), dtype=np.float32)])
        if pad_k > 0
        else np.ones((cols,), dtype=np.float32)
    )
    mask_mma = (
        mask_pad.reshape(num_k32, 4, 8)[:, _MMA_CHUNK_PERM, :].reshape(1, num_k32, 2, 16).copy()
    )

    nib_out = np.empty((rows, cols), dtype=np.uint8)
    sel_out = np.empty((rows, num_k32, 2), dtype=np.uint8)
    rs_out = np.empty((rows,), dtype=np.float32)
    j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max + 1)]
    sig_sq = 0.0
    err_sq = 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        bsz = r1 - r0
        w_c = w_f32[r0:r1]
        abs_c = np.abs(w_c)
        is_neg = np.signbit(w_c)

        abs_pad = np.pad(abs_c, ((0, 0), (0, pad_k)), mode="constant") if pad_k > 0 else abs_c
        abs_mma = (
            abs_pad.reshape(bsz, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :]
            .reshape(bsz, num_k32, 2, 16)
            .copy()
        )
        row_rms = np.maximum(np.sqrt(np.mean(abs_c * abs_c, axis=1, keepdims=True)), 1e-20) / 16.0

        best_loss = np.full((bsz, 1), np.inf, dtype=np.float32)
        best_u = np.zeros((bsz, num_k32, 2), dtype=np.int64)
        best_s = np.ones((bsz, 1), dtype=np.float32)

        for mult in j_exps:
            s = (row_rms * mult).astype(np.float32)
            z = abs_mma / s[:, :, None, None]
            err_g = np.empty((64, bsz, num_k32, 2), dtype=np.float32)
            for u in range(64):
                idx = np.searchsorted(h_np[u], z, side="left")
                q = v_np[u][idx] * s[:, :, None, None]
                diff = (q - abs_mma) * mask_mma
                err_g[u] = np.sum(diff * diff, axis=-1)

            err_p = err_g.reshape(32, 2, bsz, num_k32, 2)
            arg_a = np.argmin(err_p[..., 0], axis=0)
            min_a = np.min(err_p[..., 0], axis=0)
            arg_b = np.argmin(err_p[..., 1], axis=0)
            min_b = np.min(err_p[..., 1], axis=0)
            joint = min_a + min_b
            bh = (joint[1] < joint[0]).astype(np.int64)
            min_j = np.where(bh == 1, joint[1], joint[0])
            best_a = np.where(bh == 1, arg_a[1], arg_a[0])
            best_b = np.where(bh == 1, arg_b[1], arg_b[0])
            arg_u = np.stack([2 * best_a + bh, 2 * best_b + bh], axis=-1)
            loss = np.sum(min_j, axis=1, keepdims=True)

            better = loss < best_loss
            best_loss = np.where(better, loss, best_loss)
            best_s = np.where(better, s, best_s)
            best_u = np.where(better[:, :, None], arg_u, best_u)

        z_best = abs_mma / best_s[:, :, None, None]
        a_mma = np.empty((bsz, num_k32, 2, 16), dtype=np.uint8)
        v_mma = np.empty((bsz, num_k32, 2, 16), dtype=np.float32)
        for u in range(64):
            mask_u = best_u == u
            if not np.any(mask_u):
                continue
            idx_u = np.searchsorted(h_np[u], z_best[mask_u], side="left").astype(np.uint8)
            a_mma[mask_u] = idx_u
            v_mma[mask_u] = v_np[u][idx_u]

        q_unit = v_mma.reshape(bsz, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :].reshape(bsz, k_pad)[
            :, :cols
        ]
        a_cols = a_mma.reshape(bsz, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :].reshape(bsz, k_pad)[
            :, :cols
        ]

        if refine_l2:
            num64 = np.sum(
                abs_c.astype(np.float64) * q_unit.astype(np.float64), axis=1, keepdims=True
            )
            den64 = np.sum(q_unit.astype(np.float64) ** 2, axis=1, keepdims=True)
            s_ref = np.where(
                den64 > 0.0,
                (num64 / np.where(den64 > 0.0, den64, 1.0)).astype(np.float32),
                best_s,
            )
        else:
            s_ref = best_s

        signed_unit = np.where(is_neg, -q_unit, q_unit)
        y_c = (signed_unit * s_ref).astype(np.float64)
        w64 = w_c.astype(np.float64)
        sig_sq += float(np.sum(w64 * w64))
        err_sq += float(np.sum((w64 - y_c) ** 2))

        nib_out[r0:r1] = a_cols | (is_neg.astype(np.uint8) << np.uint8(3))
        sel_out[r0:r1] = best_u.astype(np.uint8)
        rs_out[r0:r1] = s_ref[:, 0]

    sqnr_db = (
        10.0 * math.log10(sig_sq / err_sq) if (sig_sq > 0.0 and err_sq > 0.0) else float("inf")
    )
    return nib_out, sel_out, rs_out, sqnr_db


def _quantize_lut4_silver_torch(
    weight_2d_gpu: Any,
    *,
    chunk_rows: int = 256,
) -> tuple[Any, Any, Any, float, float]:
    """GPU-vectorized `lut4_shared11` quantization returning `(nib, sel, rs, sig_sq, err_sq)`."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.lut4_silver import (  # noqa: PLC0415
        parse_lut4_e4m3_bytes,
        quantize_lut4_silver_indices_torch,
    )
    from bitloom_kernels.lut5_sel import decode_e4m3_u8_to_f32  # noqa: PLC0415

    nib_u8, sel_u8, row_scale = quantize_lut4_silver_indices_torch(
        weight_2d_gpu, refine_l2=True, chunk_rows=chunk_rows
    )
    with torch.no_grad():
        rows, cols = int(weight_2d_gpu.shape[0]), int(weight_2d_gpu.shape[1])
        pad_k = (32 - (cols % 32)) % 32
        k_pad = cols + pad_k
        num_k32 = k_pad // 32
        dev = weight_2d_gpu.device
        v_t = torch.from_numpy(decode_e4m3_u8_to_f32(parse_lut4_e4m3_bytes())).to(
            device=dev, dtype=torch.float32
        )
        perm_idx = torch.tensor(_MMA_CHUNK_PERM, device=dev, dtype=torch.long)
        u_cols = (
            sel_u8.to(torch.long)
            .repeat_interleave(16, dim=-1)
            .view(rows, num_k32, 4, 8)
            .index_select(2, perm_idx)
            .reshape(rows, k_pad)[:, :cols]
        )
        mag_idx = (nib_u8 & 0x7).to(torch.long)
        is_neg = (nib_u8 & 0x8) != 0
        q_unit = v_t[u_cols, mag_idx]
        q_signed = torch.where(is_neg, -q_unit, q_unit)
        y_f32 = q_signed * row_scale.unsqueeze(1)
        w_f32 = weight_2d_gpu.to(torch.float32)
        sig_sq = float(w_f32.to(torch.float64).square().sum().item())
        err_sq = float((w_f32.to(torch.float64) - y_f32.to(torch.float64)).square().sum().item())
    return nib_u8, sel_u8, row_scale, sig_sq, err_sq


def _pack_lut4_silver_torch_or_numpy(
    nib_u8: Any,
    sel_u8: Any,
    row_scale: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-swizzle GPU `(nib, sel)` via CUDA `lut4_silver_pack` when available, else NumPy."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.lut4_silver import (  # noqa: PLC0415
        ensure_lut4_silver_ops_registered,
        is_lut4_silver_cuda_available,
    )

    if nib_u8.is_cuda and is_lut4_silver_cuda_available(min_sm=80):
        ensure_lut4_silver_ops_registered()
        q_nib_t, q_sel_t = torch.ops.bitloom.lut4_silver_pack(
            nib_u8.contiguous(), sel_u8.contiguous()
        )
        return (
            _torch_u32_to_numpy(q_nib_t),
            _torch_u32_to_numpy(q_sel_t),
            row_scale.detach().cpu().numpy().astype(np.float32, copy=True),
        )
    return pack_lut4_silver_arrays_numpy(
        nib_u8.detach().cpu().numpy(),
        sel_u8.detach().cpu().numpy(),
        row_scale.detach().cpu().numpy(),
    )


def quantize_and_pack_lut4_silver_2d(
    weight_2d: np.ndarray,
    *,
    resolved_device: str = "cpu",
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize & pre-swizzle one 2D `[N, K]` matrix into `(q_nib, q_sel, row_scale, sqnr_db)`."""
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        dev = torch.device(resolved_device)
        with torch.no_grad():
            w_t = torch.from_numpy(np.ascontiguousarray(weight_2d, dtype=np.float32)).to(device=dev)
            nib_u8, sel_u8, rs_t, sig_sq, err_sq = _quantize_lut4_silver_torch(
                w_t, chunk_rows=chunk_rows
            )
            q_nib, q_sel, rs_np = _pack_lut4_silver_torch_or_numpy(nib_u8, sel_u8, rs_t)
            del w_t, nib_u8, sel_u8, rs_t
        sqnr_db = (
            10.0 * math.log10(sig_sq / err_sq) if (sig_sq > 0.0 and err_sq > 0.0) else float("inf")
        )
        return q_nib, q_sel, rs_np, sqnr_db

    nib, sel, rs, sqnr_db = quantize_lut4_silver_numpy(weight_2d)
    q_nib, q_sel, rs_np = pack_lut4_silver_arrays_numpy(nib, sel, rs)
    return q_nib, q_sel, rs_np, sqnr_db


def quantize_and_pack_lut4_silver_3d(
    weights_3d: Any,
    expert_ids: Sequence[int],
    *,
    n_rows: int,
    k_cols: int,
    resolved_device: str = "cpu",
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize & pre-swizzle `[E_b, N, K]` backbone experts into `(q_nib, q_sel, rs, sqnr_db)`."""
    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    num_k32 = (k_cols + 31) // 32

    if not expert_ids:
        return (
            np.empty((0, num_n16, num_k64, 32, 4), dtype=np.uint32),
            np.empty((0, num_n16, num_k64, 11), dtype=np.uint32),
            np.empty((0, n_rows), dtype=np.float32),
            float("inf"),
        )

    is_pt = _is_torch_tensor(weights_3d)

    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        dev = torch.device(resolved_device)
        e_batch = max(1, min(len(expert_ids), max(1, (8 * 1024 * 1024) // max(n_rows * k_cols, 1))))
        q_nib_parts: list[np.ndarray] = []
        q_sel_parts: list[np.ndarray] = []
        rs_parts: list[np.ndarray] = []
        sig_tot = 0.0
        err_tot = 0.0
        with torch.no_grad():
            for i0 in range(0, len(expert_ids), e_batch):
                sub_ids = list(expert_ids[i0 : i0 + e_batch])
                eb = len(sub_ids)
                if is_pt:
                    idx_t = torch.tensor(sub_ids, dtype=torch.long, device=weights_3d.device)
                    w_sub = weights_3d.index_select(0, idx_t).to(device=dev, dtype=torch.float32)
                else:
                    w_np = np.ascontiguousarray(
                        np.stack([np.asarray(weights_3d[e], dtype=np.float32) for e in sub_ids]),
                        dtype=np.float32,
                    )
                    w_sub = torch.from_numpy(w_np).to(device=dev)
                nib_f, sel_f, rs_f, sig_s, err_s = _quantize_lut4_silver_torch(
                    w_sub.reshape(eb * n_rows, k_cols), chunk_rows=chunk_rows
                )
                sig_tot += sig_s
                err_tot += err_s
                q_nib_b, q_sel_b, rs_b = _pack_lut4_silver_torch_or_numpy(
                    nib_f.view(eb, n_rows, k_cols),
                    sel_f.view(eb, n_rows, num_k32, 2),
                    rs_f.view(eb, n_rows),
                )
                q_nib_parts.append(q_nib_b)
                q_sel_parts.append(q_sel_b)
                rs_parts.append(rs_b)
                del w_sub, nib_f, sel_f, rs_f
            torch.cuda.empty_cache()

        sqnr_db = (
            10.0 * math.log10(sig_tot / err_tot)
            if (sig_tot > 0.0 and err_tot > 0.0)
            else float("inf")
        )
        return (
            np.ascontiguousarray(np.concatenate(q_nib_parts, axis=0), dtype=np.uint32),
            np.ascontiguousarray(np.concatenate(q_sel_parts, axis=0), dtype=np.uint32),
            np.ascontiguousarray(np.concatenate(rs_parts, axis=0), dtype=np.float32),
            sqnr_db,
        )

    q_nib_list: list[np.ndarray] = []
    q_sel_list: list[np.ndarray] = []
    rs_list: list[np.ndarray] = []
    sqnr_num = 0.0
    sqnr_den = 0.0
    for eid in expert_ids:
        w_e = (
            weights_3d[eid].detach().float().cpu().numpy()
            if is_pt
            else np.asarray(weights_3d[eid], dtype=np.float32)
        )
        qn, qs, rs, sqnr_e = quantize_and_pack_lut4_silver_2d(
            w_e, resolved_device="cpu", chunk_rows=chunk_rows
        )
        q_nib_list.append(qn)
        q_sel_list.append(qs)
        rs_list.append(rs)
        if math.isfinite(sqnr_e):
            sqnr_num += sqnr_e
            sqnr_den += 1.0

    avg_sqnr = (sqnr_num / sqnr_den) if sqnr_den > 0.0 else float("inf")
    return (
        np.ascontiguousarray(np.stack(q_nib_list, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(q_sel_list, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32),
        avg_sqnr,
    )


def export_packed_lut4_silver_moe_layer(
    prefix: str,
    w13_weight: Any,
    w2_weight: Any,
    *,
    shared_w13: Any | None = None,
    shared_w2: Any | None = None,
    super_expert_policy: SuperExpertPolicy | None = None,
    dense_group_size: int = 32,
    resolved_device: str = "cpu",
) -> tuple[dict[str, np.ndarray], set[str], dict[str, Any]]:
    """Export one 3D Reverse MoE layer in Format v3 `lut4_silver` + BF16 Super + Gold Shared."""
    num_e, two_inter, hidden = _tensor_shape_3d(w13_weight, "w13_weight")
    num_e2, hidden2, inter = _tensor_shape_3d(w2_weight, "w2_weight")
    if num_e2 != num_e or hidden2 != hidden or two_inter != 2 * inter:
        raise ValueError(
            f"MoE shape mismatch for {prefix!r}: w13={(num_e, two_inter, hidden)} vs "
            f"w2={(num_e2, hidden2, inter)}"
        )
    if (shared_w13 is None) != (shared_w2 is None):
        raise ValueError("shared_w13 and shared_w2 must both be provided or both None")

    policy = super_expert_policy if super_expert_policy is not None else SuperExpertPolicy()
    super_ids, backbone_ids = resolve_super_expert_ids(prefix, num_e, policy)

    p = f"{prefix}." if prefix else ""
    tensors: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()

    w13_qn, w13_qs, w13_rs, w13_sqnr = quantize_and_pack_lut4_silver_3d(
        w13_weight,
        backbone_ids,
        n_rows=two_inter,
        k_cols=hidden,
        resolved_device=resolved_device,
    )
    w2_qn, w2_qs, w2_rs, w2_sqnr = quantize_and_pack_lut4_silver_3d(
        w2_weight,
        backbone_ids,
        n_rows=hidden,
        k_cols=inter,
        resolved_device=resolved_device,
    )

    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT4_NIB}"] = w13_qn
    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT4_SEL}"] = w13_qs
    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT4_ROW_SCALE}"] = w13_rs

    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT4_NIB}"] = w2_qn
    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT4_SEL}"] = w2_qs
    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT4_ROW_SCALE}"] = w2_rs

    w13_b_bytes = int(w13_qn.nbytes + w13_qs.nbytes + w13_rs.nbytes)
    w2_b_bytes = int(w2_qn.nbytes + w2_qs.nbytes + w2_rs.nbytes)

    if super_ids:
        super_w13_arr = np.ascontiguousarray(
            np.stack([_extract_bf16_as_f32_numpy(w13_weight[i]) for i in super_ids], axis=0),
            dtype=np.float32,
        )
        super_w2_arr = np.ascontiguousarray(
            np.stack([_extract_bf16_as_f32_numpy(w2_weight[i]) for i in super_ids], axis=0),
            dtype=np.float32,
        )
    else:
        super_w13_arr = np.empty((0, two_inter, hidden), dtype=np.float32)
        super_w2_arr = np.empty((0, hidden, inter), dtype=np.float32)
    tensors[f"{p}super_w13"] = super_w13_arr
    tensors[f"{p}super_w2"] = super_w2_arr
    bf16_keys.add(f"{p}super_w13")
    bf16_keys.add(f"{p}super_w2")
    super_bytes = int(super_w13_arr.size + super_w2_arr.size) * 2

    orig_bytes = num_e * (two_inter * hidden + hidden * inter) * 2
    shared_mode = "none"
    shared_packed_bytes = 0
    if shared_w13 is not None and shared_w2 is not None:
        s13_rows, s13_cols = _tensor_shape_2d(shared_w13, "shared_w13")
        s2_rows, s2_cols = _tensor_shape_2d(shared_w2, "shared_w2")
        orig_bytes += (s13_rows * s13_cols + s2_rows * s2_cols) * 2
        s13_np = (
            shared_w13.detach().float().cpu().numpy()
            if _is_torch_tensor(shared_w13)
            else np.asarray(shared_w13, dtype=np.float32)
        )
        s2_np = (
            shared_w2.detach().float().cpu().numpy()
            if _is_torch_tensor(shared_w2)
            else np.asarray(shared_w2, dtype=np.float32)
        )
        if policy.quantize_shared_experts:
            # BitLoom Silver keeps Shared MLP at `lut5_sel` Gold (`g=32`, NO-SINQ).
            shared_mode = "lut5_sel"
            for tag, mat in (("shared_w13", s13_np), ("shared_w2", s2_np)):
                qm, qs, qsel, rs, _ = quantize_and_pack_lut5_2d(
                    mat, group_size=dense_group_size, resolved_device=resolved_device
                )
                tensors[f"{p}{tag}_{TENSOR_SUFFIX_LUT5_MAG}"] = qm
                tensors[f"{p}{tag}_{TENSOR_SUFFIX_LUT5_SIGN}"] = qs
                tensors[f"{p}{tag}_{TENSOR_SUFFIX_LUT5_SEL}"] = qsel
                tensors[f"{p}{tag}_{TENSOR_SUFFIX_LUT5_ROW_SCALE}"] = rs
                shared_packed_bytes += int(qm.nbytes + qs.nbytes + qsel.nbytes + rs.nbytes)
        else:
            shared_mode = "bf16"
            tensors[f"{p}shared_w13"] = np.ascontiguousarray(s13_np, dtype=np.float32)
            tensors[f"{p}shared_w2"] = np.ascontiguousarray(s2_np, dtype=np.float32)
            bf16_keys.add(f"{p}shared_w13")
            bf16_keys.add(f"{p}shared_w2")
            shared_packed_bytes += int(s13_np.size + s2_np.size) * 2

    packed_bytes = w13_b_bytes + w2_b_bytes + super_bytes + shared_packed_bytes
    b_w13_elems = len(backbone_ids) * two_inter * hidden
    b_w2_elems = len(backbone_ids) * hidden * inter
    b_elems = b_w13_elems + b_w2_elems
    tot_elems = orig_bytes // 2

    record: dict[str, Any] = {
        "prefix": prefix,
        "primitive": FormatPrimitive.LUT4_SILVER.value,
        "num_experts": num_e,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "backbone_experts": len(backbone_ids),
        "super_expert_ids": list(super_ids),
        "shared_mode": shared_mode,
        "k_group": 64,
        "logical_bits": 4,
        "w13_sqnr_db": _safe_round(w13_sqnr, 3),
        "w2_sqnr_db": _safe_round(w2_sqnr, 3),
        "w13_effective_bpw": _safe_round(
            (w13_b_bytes * 8.0 / b_w13_elems) if b_w13_elems else None
        ),
        "w2_effective_bpw": _safe_round((w2_b_bytes * 8.0 / b_w2_elems) if b_w2_elems else None),
        "backbone_effective_bpw": _safe_round(
            ((w13_b_bytes + w2_b_bytes) * 8.0 / b_elems) if b_elems else None
        ),
        "effective_bpw": _safe_round((packed_bytes * 8.0 / tot_elems) if tot_elems else None),
        "original_bf16_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio_vs_bf16": round(orig_bytes / packed_bytes, 4) if packed_bytes else 0.0,
        "_backbone_w13_elems": b_w13_elems,
        "_backbone_w2_elems": b_w2_elems,
        "_backbone_bytes": w13_b_bytes + w2_b_bytes,
        "_super_params": len(super_ids) * (two_inter * hidden + hidden * inter),
    }
    return tensors, bf16_keys, record


__all__ = [
    "export_packed_lut4_silver_moe_layer",
    "pack_lut4_silver_arrays_numpy",
    "parse_lut4_codebook_u8",
    "quantize_and_pack_lut4_silver_2d",
    "quantize_and_pack_lut4_silver_3d",
    "quantize_lut4_silver_numpy",
    "unpack_lut4_silver_arrays_numpy",
]
