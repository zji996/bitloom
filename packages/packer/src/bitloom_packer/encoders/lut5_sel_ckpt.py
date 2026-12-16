"""Format v3 (`format_version="0.3"`) Selectable E4M3 LUT5 Gold checkpoint packer.

Implements zero-SINQ, zero-pad (`K % 64 == 0` exact, e.g. `K=704 = 11x64`) offline packing:
- 2D Dense linear layers (Attention, GDN, shared Dense MLP): `lut5_sel` (`g=32` default) with
  1-step closed-form L2 row-scale refinement and zero `input_scale` / RMSNorm mutation.
- 3D / per-expert MoE layers: calibration-free Super Expert sensitivity probe (`m <= 4`
  lossless BF16 Super Experts) + GPU-batched `lut5_sel` (`g=64` default) backbone experts.
- Throat layers (`embed_tokens`, `lm_head`, `mtp.*`/`assistant.*`/`dflash*` draft heads):
  0-ULP lossless `bitmap_bf16` (`k_group=256`).
- Control plane (`router`, norms, vision/audio towers, `hc_*`) and Host PLE N-gram tables:
  native BF16/FP32 passthrough.
"""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.schema import (
    FORMAT_VERSION_V3,
    LUT5_CODEBOOK_SHA256,
    LUT5_E4M3_HEX,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT5_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)

from bitloom_packer.analyzers.entropy import classify_layer_name
from bitloom_packer.analyzers.moe_probe import select_super_experts_by_sensitivity
from bitloom_packer.encoders._moe_ckpt_routing import (
    _control_plane_skip_hint,
    _discover_moe_layers_from_entries,
    _extract_bf16_as_f32_numpy,
    _is_control_plane_tensor,
    _is_draft_head_tensor,
    _is_host_offload_ngram_tensor,
    _is_router_tensor,
    _is_torch_tensor,
    _per_expert_2d_moe_prefix,
    _tensor_shape_2d,
    _tensor_shape_3d,
    resolve_super_expert_ids,
)
from bitloom_packer.encoders.checkpoint import (
    _copy_hf_auxiliary_files,
    _matches_skip_pattern,
    _safe_round,
    _strip_weight_suffix,
    _torch_u32_to_numpy,
    resolve_pack_device,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    iter_loaded_safetensors,
    iter_safetensors_entries,
)

_HALF_COL_MAP = np.array(
    [
        [4 * t + 0, 4 * t + 1, 4 * t + 2, 4 * t + 3, 16 + 4 * t, 17 + 4 * t, 18 + 4 * t, 19 + 4 * t]
        for t in range(4)
    ],
    dtype=np.int64,
)
_NIB_SHIFTS = np.arange(8, dtype=np.uint32) * np.uint32(4)
_BIT_SHIFTS = np.arange(8, dtype=np.uint32)


def _lut5_codebook_f32() -> tuple[np.ndarray, np.ndarray]:
    """Return `(V_f32 [16, 16], H_f32 [16, 15])` positive-normal E4M3 codebook and midpoints."""
    raw = bytes.fromhex(LUT5_E4M3_HEX)
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(16, 16)
    exp = ((u8 >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mant = (u8 & np.uint8(0x07)).astype(np.int32)
    normal_val = np.ldexp(1.0 + mant.astype(np.float64) / 8.0, exp - 7)
    sub_val = np.ldexp(mant.astype(np.float64) / 8.0, -6)
    v_f32 = np.where(exp == 0, sub_val, normal_val).astype(np.float32)
    h_f32 = (0.5 * (v_f32[:, 1:] + v_f32[:, :-1])).astype(np.float32)
    return v_f32, h_f32


def _compute_sqnr_db_f64(sig_sq: float, err_sq: float) -> float:
    if sig_sq <= 0.0:
        return float("inf")
    if err_sq <= 0.0:
        return float("inf")
    return float(10.0 * math.log10(sig_sq / err_sq))


def pack_lut5_sel_arrays_numpy(
    mag_idx: np.ndarray,
    sign_bits: np.ndarray,
    sel_idx: np.ndarray,
    *,
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-swizzle 2D `[N, K]` or 3D `[E, N, K]` `(mag, sign, sel)` into MMA-fragment layout."""
    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(f"lut5_sel group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}")

    mag = np.asarray(mag_idx, dtype=np.uint8)
    sgn = np.asarray(sign_bits, dtype=np.uint8)
    sel = np.asarray(sel_idx, dtype=np.uint8)
    is_3d = mag.ndim == 3
    if not is_3d:
        mag = mag[None, :, :]
        sgn = sgn[None, :, :]
        sel = sel[None, :, :]

    b_sz, n_rows, k_cols = mag.shape
    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    n_pad = num_n16 * 16
    k_pad = num_k64 * 64
    g_pad = k_pad // group_size
    num_groups_in = (k_cols + group_size - 1) // group_size

    mag_p = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sgn_p = np.zeros((b_sz, n_pad, k_pad), dtype=np.uint8)
    sel_p = np.zeros((b_sz, n_pad, g_pad), dtype=np.uint8)
    mag_p[:, :n_rows, :k_cols] = mag & np.uint8(0x0F)
    sgn_p[:, :n_rows, :k_cols] = sgn & np.uint8(0x01)
    sel_p[:, :n_rows, :num_groups_in] = sel & np.uint8(0x0F)

    m_t = mag_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    s_t = sgn_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2, 32)
    m_g = np.transpose(np.take(m_t, _HALF_COL_MAP, axis=-1), (0, 1, 4, 3, 6, 5, 2, 7)).astype(
        np.uint32
    )
    s_g = np.transpose(np.take(s_t, _HALF_COL_MAP, axis=-1), (0, 1, 4, 3, 6, 5, 2, 7)).astype(
        np.uint32
    )

    m_words = np.sum(m_g << _NIB_SHIFTS, axis=-1, dtype=np.uint32)
    s_bytes = np.sum(s_g << _BIT_SHIFTS, axis=-1, dtype=np.uint32)
    q_mag = np.ascontiguousarray(m_words.reshape(b_sz, num_n16, num_k64, 32, 4), dtype=np.uint32)
    s_flat = s_bytes.reshape(b_sz, num_n16, num_k64, 32, 4)
    q_sign = np.ascontiguousarray(
        s_flat[..., 0]
        | (s_flat[..., 1] << np.uint32(8))
        | (s_flat[..., 2] << np.uint32(16))
        | (s_flat[..., 3] << np.uint32(24)),
        dtype=np.uint32,
    )

    if group_size == 64:
        sel_t = np.transpose(sel_p.reshape(b_sz, num_n16, 2, 8, num_k64), (0, 1, 4, 3, 2))
        q_sel = np.ascontiguousarray(
            (sel_t[..., 0] | (sel_t[..., 1] << np.uint8(4))).astype(np.uint8)
        )
    else:
        sel_t = np.transpose(sel_p.reshape(b_sz, num_n16, 2, 8, num_k64, 2), (0, 1, 4, 3, 5, 2))
        q_sel = np.ascontiguousarray(
            (sel_t[..., 0] | (sel_t[..., 1] << np.uint8(4))).astype(np.uint8)
        )

    if not is_3d:
        return q_mag[0], q_sign[0], q_sel[0]
    return q_mag, q_sign, q_sel


def quantize_lut5_sel_numpy(
    weight_2d: np.ndarray,
    *,
    group_size: int = 32,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 5,
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-NumPy NO-SINQ `lut5_sel` quantizer with 1-step L2 row-scale refinement."""
    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(f"lut5_sel group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}")

    w_f32 = np.ascontiguousarray(weight_2d, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w_f32.shape}")
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    pad_k = (group_size - (cols % group_size)) % group_size
    k_pad = cols + pad_k
    num_groups = k_pad // group_size

    if rows == 0 or cols == 0:
        return (
            np.empty((rows, cols), dtype=np.uint8),
            np.empty((rows, cols), dtype=np.uint8),
            np.empty((rows, num_groups), dtype=np.uint8),
            np.empty((rows,), dtype=np.float32),
            float("inf"),
        )

    v_f32, h_f32 = _lut5_codebook_f32()
    abs_w = np.abs(w_f32)
    sign_out = (w_f32 < 0.0).astype(np.uint8)
    row_rms = np.maximum(np.sqrt(np.mean(abs_w * abs_w, axis=1, keepdims=True)), 1e-20) / 16.0
    j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max)]

    mag_out = np.empty((rows, cols), dtype=np.uint8)
    sel_out = np.empty((rows, num_groups), dtype=np.uint8)
    scale_out = np.empty((rows,), dtype=np.float32)

    sig_sq = 0.0
    err_sq = 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        bsz = r1 - r0
        abs_c = abs_w[r0:r1]
        r_c = row_rms[r0:r1]
        if pad_k > 0:
            abs_pad = np.pad(abs_c, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0)
        else:
            abs_pad = abs_c

        best_loss = np.full((bsz, 1), np.inf, dtype=np.float32)
        best_u = np.zeros((bsz, num_groups), dtype=np.int64)
        best_s = np.ones((bsz, 1), dtype=np.float32)

        for mult in j_exps:
            s = (r_c * np.float32(mult)).astype(np.float32)
            z = abs_pad / s
            z_flat = z.reshape(-1)
            e_all = np.empty((16, bsz, num_groups), dtype=np.float32)
            for u_idx in range(16):
                idx = np.searchsorted(h_f32[u_idx], z_flat)
                q = v_f32[u_idx, idx].reshape(bsz, k_pad) * s
                diff = q - abs_pad
                e_all[u_idx] = (diff * diff).reshape(bsz, num_groups, group_size).sum(axis=-1)
            arg_u = np.argmin(e_all, axis=0)
            min_e = np.take_along_axis(e_all, arg_u[None, :, :], axis=0)[0]
            loss = min_e.sum(axis=1, keepdims=True)
            better = loss < best_loss
            best_loss = np.where(better, loss, best_loss)
            best_s = np.where(better, s, best_s)
            best_u = np.where(better, arg_u, best_u)

        z_best = (abs_pad / best_s).reshape(bsz, num_groups, group_size)
        a_best = np.empty((bsz, num_groups, group_size), dtype=np.uint8)
        v_mag_pad = np.empty((bsz, num_groups, group_size), dtype=np.float32)
        for u_idx in range(16):
            mask = best_u == u_idx
            if not np.any(mask):
                continue
            idx_u = np.searchsorted(h_f32[u_idx], z_best[mask])
            a_best[mask] = idx_u.astype(np.uint8)
            v_mag_pad[mask] = v_f32[u_idx, idx_u]

        mag_c = a_best.reshape(bsz, k_pad)[:, :cols]
        v_mag = v_mag_pad.reshape(bsz, k_pad)[:, :cols]
        mag_out[r0:r1] = mag_c
        sel_out[r0:r1] = best_u.astype(np.uint8)

        abs_c64 = abs_c.astype(np.float64)
        v_mag64 = v_mag.astype(np.float64)
        if refine_l2:
            num64 = np.sum(abs_c64 * v_mag64, axis=1)
            den64 = np.sum(v_mag64 * v_mag64, axis=1)
            s_ref = np.where(den64 > 0.0, (num64 / den64).astype(np.float32), best_s[:, 0])
            scale_out[r0:r1] = s_ref
        else:
            s_ref = best_s[:, 0]
            scale_out[r0:r1] = s_ref

        recon_abs = v_mag64 * s_ref.astype(np.float64)[:, None]
        diff64 = abs_c64 - recon_abs
        sig_sq += float(np.sum(abs_c64 * abs_c64))
        err_sq += float(np.sum(diff64 * diff64))

    return mag_out, sign_out, sel_out, scale_out, _compute_sqnr_db_f64(sig_sq, err_sq)


def _quantize_lut5_indices_and_sqnr_torch(
    w_2d_gpu: Any,
    *,
    group_size: int,
    chunk_rows: int = 512,
) -> tuple[Any, Any, Any, Any, float, float]:
    """GPU-vectorized `lut5_sel` quantization returning `(mag, sign, sel, rs, sig_sq, err_sq)`."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
        decode_e4m3_u8_to_f32,
        parse_lut5_e4m3_bytes,
        quantize_lut5_sel_indices_torch,
    )

    mag_u8, sign_u8, sel_u8, row_scale = quantize_lut5_sel_indices_torch(
        w_2d_gpu,
        group_size=group_size,
        refine_l2=True,
        chunk_rows=chunk_rows,
    )
    rows, cols = int(w_2d_gpu.shape[0]), int(w_2d_gpu.shape[1])
    if rows == 0 or cols == 0:
        return mag_u8, sign_u8, sel_u8, row_scale, 0.0, 0.0

    v_t = torch.from_numpy(decode_e4m3_u8_to_f32(parse_lut5_e4m3_bytes())).to(
        device=w_2d_gpu.device, dtype=torch.float32
    )
    sig_sq = 0.0
    err_sq = 0.0
    pad_k = (group_size - (cols % group_size)) % group_size
    k_pad = cols + pad_k
    num_groups = k_pad // group_size
    with torch.no_grad():
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            abs_c = w_2d_gpu[r0:r1].to(torch.float32).abs()
            sel_c = sel_u8[r0:r1].to(torch.int64)
            mag_c = mag_u8[r0:r1].to(torch.int64)
            if pad_k > 0:
                mag_pad = torch.nn.functional.pad(mag_c, (0, pad_k), value=0)
            else:
                mag_pad = mag_c
            v_sel = v_t[sel_c]  # [bsz, num_groups, 16]
            v_mag = v_sel.gather(2, mag_pad.view(r1 - r0, num_groups, group_size)).view(
                r1 - r0, k_pad
            )[:, :cols]
            recon_abs = v_mag * row_scale[r0:r1].unsqueeze(1)
            diff = abs_c - recon_abs
            sig_sq += float(abs_c.to(torch.float64).square().sum().item())
            err_sq += float(diff.to(torch.float64).square().sum().item())

    return mag_u8, sign_u8, sel_u8, row_scale, sig_sq, err_sq


def _pack_indices_gpu_or_numpy(
    mag_u8: Any,
    sign_u8: Any,
    sel_u8: Any,
    *,
    group_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-swizzle GPU `(mag, sign, sel)` via CUDA `lut5_sel_pack` when available, else NumPy."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
        ensure_lut5_sel_ops_registered,
        is_lut5_sel_cuda_available,
    )

    if mag_u8.is_cuda and is_lut5_sel_cuda_available(min_sm=80):
        ensure_lut5_sel_ops_registered()
        q_mag_t, q_sign_t, q_sel_t = torch.ops.bitloom.lut5_sel_pack(
            mag_u8.contiguous(), sign_u8.contiguous(), sel_u8.contiguous(), int(group_size)
        )
        return (
            _torch_u32_to_numpy(q_mag_t),
            _torch_u32_to_numpy(q_sign_t),
            q_sel_t.detach().cpu().numpy().astype(np.uint8, copy=True),
        )
    return pack_lut5_sel_arrays_numpy(
        mag_u8.detach().cpu().numpy(),
        sign_u8.detach().cpu().numpy(),
        sel_u8.detach().cpu().numpy(),
        group_size=group_size,
    )


def quantize_and_pack_lut5_2d(
    weight_2d: np.ndarray,
    *,
    group_size: int = 32,
    resolved_device: str = "cpu",
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize & pre-swizzle one 2D `[N, K]` matrix into `(q_mag, q_sign, q_sel, rs, sqnr_db)`."""
    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(f"lut5_sel group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}")

    rows, cols = int(weight_2d.shape[0]), int(weight_2d.shape[1])
    if resolved_device != "cpu" and rows > 0 and cols > 0:
        import torch  # noqa: PLC0415

        torch_dev = torch.device(resolved_device)
        with torch.no_grad():
            w_gpu = torch.as_tensor(
                np.ascontiguousarray(weight_2d, dtype=np.float32),
                dtype=torch.float32,
                device=torch_dev,
            )
            mag_u8, sign_u8, sel_u8, rs_gpu, sig_sq, err_sq = _quantize_lut5_indices_and_sqnr_torch(
                w_gpu, group_size=group_size, chunk_rows=chunk_rows
            )
            q_mag, q_sign, q_sel = _pack_indices_gpu_or_numpy(
                mag_u8, sign_u8, sel_u8, group_size=group_size
            )
            rs_np = rs_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
            del w_gpu, mag_u8, sign_u8, sel_u8, rs_gpu
        return q_mag, q_sign, q_sel, rs_np, _compute_sqnr_db_f64(sig_sq, err_sq)

    mag_u8, sign_u8, sel_u8, rs_np, sqnr_db = quantize_lut5_sel_numpy(
        weight_2d, group_size=group_size, refine_l2=True, chunk_rows=min(chunk_rows, 256)
    )
    q_mag, q_sign, q_sel = pack_lut5_sel_arrays_numpy(
        mag_u8, sign_u8, sel_u8, group_size=group_size
    )
    return q_mag, q_sign, q_sel, rs_np, sqnr_db


def quantize_and_pack_lut5_3d(
    weights_3d: Any,
    expert_ids: tuple[int, ...],
    *,
    n_rows: int,
    k_cols: int,
    group_size: int = 64,
    resolved_device: str = "cpu",
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize & pre-swizzle 3D `[E_b, N, K]` MoE backbone weights (batched on GPU, zero pad)."""
    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(f"lut5_sel group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}")

    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    sel_tail = (8,) if group_size == 64 else (8, 2)
    if not expert_ids or n_rows == 0 or k_cols == 0:
        return (
            np.empty((0, num_n16, num_k64, 32, 4), dtype=np.uint32),
            np.empty((0, num_n16, num_k64, 32), dtype=np.uint32),
            np.empty((0, num_n16, num_k64, *sel_tail), dtype=np.uint8),
            np.empty((0, n_rows), dtype=np.float32),
            float("inf"),
        )

    is_pt = _is_torch_tensor(weights_3d)
    num_groups = (k_cols + group_size - 1) // group_size

    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch_dev = torch.device(resolved_device)
        batch_e = max(1, min(len(expert_ids), 16384 // max(1, n_rows)))
        q_mag_parts: list[np.ndarray] = []
        q_sign_parts: list[np.ndarray] = []
        q_sel_parts: list[np.ndarray] = []
        rs_parts: list[np.ndarray] = []
        sig_sq_tot = 0.0
        err_sq_tot = 0.0

        with torch.no_grad():
            for i0 in range(0, len(expert_ids), batch_e):
                sub_ids = expert_ids[i0 : i0 + batch_e]
                cur_b = len(sub_ids)
                if is_pt:
                    idx_t = torch.tensor(list(sub_ids), dtype=torch.long, device=weights_3d.device)
                    w_sub = weights_3d.index_select(0, idx_t).to(
                        device=torch_dev, dtype=torch.float32
                    )
                else:
                    w_np = np.ascontiguousarray(
                        np.stack([weights_3d[eid] for eid in sub_ids], axis=0), dtype=np.float32
                    )
                    w_sub = torch.as_tensor(w_np, dtype=torch.float32, device=torch_dev)
                w_flat = w_sub.reshape(cur_b * n_rows, k_cols)
                mag_f, sgn_f, sel_f, rs_f, sig_sq, err_sq = _quantize_lut5_indices_and_sqnr_torch(
                    w_flat, group_size=group_size, chunk_rows=chunk_rows
                )
                sig_sq_tot += sig_sq
                err_sq_tot += err_sq
                mag_3d = mag_f.view(cur_b, n_rows, k_cols)
                sgn_3d = sgn_f.view(cur_b, n_rows, k_cols)
                sel_3d = sel_f.view(cur_b, n_rows, num_groups)
                qm_np, qs_np, qsel_np = _pack_indices_gpu_or_numpy(
                    mag_3d, sgn_3d, sel_3d, group_size=group_size
                )
                q_mag_parts.append(qm_np)
                q_sign_parts.append(qs_np)
                q_sel_parts.append(qsel_np)
                rs_parts.append(
                    rs_f.view(cur_b, n_rows).detach().cpu().numpy().astype(np.float32, copy=True)
                )
                del w_sub, w_flat, mag_f, sgn_f, sel_f, rs_f, mag_3d, sgn_3d, sel_3d

        return (
            np.ascontiguousarray(np.concatenate(q_mag_parts, axis=0), dtype=np.uint32),
            np.ascontiguousarray(np.concatenate(q_sign_parts, axis=0), dtype=np.uint32),
            np.ascontiguousarray(np.concatenate(q_sel_parts, axis=0), dtype=np.uint8),
            np.ascontiguousarray(np.concatenate(rs_parts, axis=0), dtype=np.float32),
            _compute_sqnr_db_f64(sig_sq_tot, err_sq_tot),
        )

    # Pure-CPU NumPy path
    q_mag_list: list[np.ndarray] = []
    q_sign_list: list[np.ndarray] = []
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
        qm, qs, qsel, rs, sqnr_e = quantize_and_pack_lut5_2d(
            w_e, group_size=group_size, resolved_device="cpu", chunk_rows=chunk_rows
        )
        q_mag_list.append(qm)
        q_sign_list.append(qs)
        q_sel_list.append(qsel)
        rs_list.append(rs)
        if math.isfinite(sqnr_e):
            sqnr_num += sqnr_e
            sqnr_den += 1.0

    avg_sqnr = (sqnr_num / sqnr_den) if sqnr_den > 0.0 else float("inf")
    return (
        np.ascontiguousarray(np.stack(q_mag_list, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(q_sign_list, axis=0), dtype=np.uint32),
        np.ascontiguousarray(np.stack(q_sel_list, axis=0), dtype=np.uint8),
        np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32),
        avg_sqnr,
    )


def export_packed_lut5_moe_layer(
    prefix: str,
    w13_weight: Any,
    w2_weight: Any,
    *,
    shared_w13: Any | None = None,
    shared_w2: Any | None = None,
    super_expert_policy: SuperExpertPolicy | None = None,
    moe_group_size: int = 64,
    dense_group_size: int = 32,
    resolved_device: str = "cpu",
) -> tuple[dict[str, np.ndarray], set[str], dict[str, Any]]:
    """Export one 3D Reverse MoE layer in Format v3 `lut5_sel` + lossless BF16 Super Experts."""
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

    w13_qm, w13_qs, w13_qsel, w13_rs, w13_sqnr = quantize_and_pack_lut5_3d(
        w13_weight,
        backbone_ids,
        n_rows=two_inter,
        k_cols=hidden,
        group_size=moe_group_size,
        resolved_device=resolved_device,
    )
    w2_qm, w2_qs, w2_qsel, w2_rs, w2_sqnr = quantize_and_pack_lut5_3d(
        w2_weight,
        backbone_ids,
        n_rows=hidden,
        k_cols=inter,
        group_size=moe_group_size,
        resolved_device=resolved_device,
    )

    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT5_MAG}"] = w13_qm
    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT5_SIGN}"] = w13_qs
    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT5_SEL}"] = w13_qsel
    tensors[f"{p}w13_{TENSOR_SUFFIX_LUT5_ROW_SCALE}"] = w13_rs

    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT5_MAG}"] = w2_qm
    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT5_SIGN}"] = w2_qs
    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT5_SEL}"] = w2_qsel
    tensors[f"{p}w2_{TENSOR_SUFFIX_LUT5_ROW_SCALE}"] = w2_rs

    w13_b_bytes = int(w13_qm.nbytes + w13_qs.nbytes + w13_qsel.nbytes + w13_rs.nbytes)
    w2_b_bytes = int(w2_qm.nbytes + w2_qs.nbytes + w2_qsel.nbytes + w2_rs.nbytes)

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
        "primitive": FormatPrimitive.LUT5_SEL.value,
        "num_experts": num_e,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "backbone_experts": len(backbone_ids),
        "super_expert_ids": list(super_ids),
        "shared_mode": shared_mode,
        "k_group": moe_group_size,
        "logical_bits": 5,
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


def pack_gold_lut5_sel_checkpoint(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    dense_group_size: int = 32,
    moe_group_size: int = 64,
    max_super_experts: int = 4,
    super_expert_policy: SuperExpertPolicy | None = None,
    pack_embed_bitmap: bool = True,
    embed_bitmap_bf16: bool = True,
    all_bitmap_bf16: bool = False,
    draft_quant_mode: str = "bitmap_bf16",
    skip_vision: bool = True,
    skip_patterns: Sequence[str] = ("router",),
    min_dim: int = 16,
    max_shard_size_gb: float = 5.0,
    device: str = "auto",
    progress_callback: Callable[[str], None] | None = None,
    ple_dtype: str = "fp8",
) -> dict[str, Any]:
    """Stream-pack a HuggingFace checkpoint into Format v3 (`format_version="0.3"`, `lut5_sel`)."""
    from bitloom_packer.encoders import ple_fp8 as _ple_fp8  # noqa: PLC0415
    from bitloom_packer.encoders._moe_ckpt_gold import _export_bitmap_bf16_layer  # noqa: PLC0415

    ple_dtype_norm = _ple_fp8.normalize_ple_dtype(ple_dtype)

    if dense_group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(
            f"dense_group_size must be one of {VALID_LUT5_K_GROUPS}, got {dense_group_size}"
        )
    if moe_group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(
            f"moe_group_size must be one of {VALID_LUT5_K_GROUPS}, got {moe_group_size}"
        )
    if max_super_experts < 0 or max_super_experts > 4:
        raise ValueError(f"max_super_experts must be in [0, 4], got {max_super_experts}")
    if max_shard_size_gb < 0.0:
        raise ValueError(f"max_shard_size_gb must be >= 0.0, got {max_shard_size_gb}")

    draft_quant_mode_norm = str(draft_quant_mode).strip().lower()
    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))
    resolved_device = resolve_pack_device(device)

    torch_dev_for_mem = None
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)

    src_path = Path(model_dir)
    dst_path = Path(out_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"model path not found: {src_path}")

    hf_config: dict[str, Any] | None = None
    if src_path.is_dir() and (src_path / "config.json").is_file():
        hf_config = json.loads((src_path / "config.json").read_text(encoding="utf-8"))

    all_entries = list(iter_safetensors_entries(src_path))
    by_name: dict[str, SafetensorEntry] = {e.name: e for e in all_entries}

    if all_bitmap_bf16:
        moe_stream: Iterator[tuple[str, dict[str, np.ndarray]]] = iter(())
        moe_consumed: set[str] = set()
    else:
        moe_stream, moe_consumed = _discover_moe_layers_from_entries(
            by_name,
            allow_empty=True,
            skip_mtp=(draft_quant_mode_norm != "inherit"),
        )

    dst_path.mkdir(parents=True, exist_ok=True)
    shard_writer = ShardedSafetensorsWriter(
        dst_path,
        max_shard_bytes=max_shard_bytes,
        single_file_name="model.bitloom.safetensors",
    )

    try:
        moe_layer_records: list[dict[str, Any]] = []
        probed_super_indices: dict[str, list[int]] = {}
        moe_orig_bytes = 0
        moe_packed_bytes = 0
        moe_backbone_params = 0
        moe_backbone_bytes = 0
        moe_super_params = 0
        moe_w13_sqnr_num = 0.0
        moe_w13_sqnr_den = 0.0
        moe_w2_sqnr_num = 0.0
        moe_w2_sqnr_den = 0.0
        moe_w2_min_sqnr: float | None = None

        for prefix, spec in moe_stream:
            w13_arr = spec["w13"]
            w2_arr = spec["w2"]
            num_e = int(w2_arr.shape[0])

            if super_expert_policy is not None:
                eff_layer_policy = super_expert_policy
                ranked = select_super_experts_by_sensitivity(
                    [w2_arr[i] for i in range(num_e)],
                    max_super_experts=min(max_super_experts, num_e) if max_super_experts > 0 else 0,
                )
                probe_list = [
                    {"expert_id": int(eid), "sensitivity_score": round(float(sc), 4)}
                    for eid, sc in ranked
                ]
            elif max_super_experts > 0:
                ranked = select_super_experts_by_sensitivity(
                    [w2_arr[i] for i in range(num_e)],
                    max_super_experts=min(max_super_experts, num_e),
                )
                chosen_ids = sorted(int(eid) for eid, _ in ranked)
                probed_super_indices[prefix] = chosen_ids
                probe_list = [
                    {"expert_id": int(eid), "sensitivity_score": round(float(sc), 4)}
                    for eid, sc in ranked
                ]
                eff_layer_policy = SuperExpertPolicy(
                    enabled=bool(chosen_ids),
                    max_super_experts_per_layer=max(max_super_experts, 1),
                    super_expert_indices={prefix: chosen_ids},
                )
            else:
                eff_layer_policy = SuperExpertPolicy(enabled=False)
                probe_list = []

            moe_tensors, moe_bf16_keys, moe_rec = export_packed_lut5_moe_layer(
                prefix,
                w13_arr,
                w2_arr,
                shared_w13=spec.get("shared_w13"),
                shared_w2=spec.get("shared_w2"),
                super_expert_policy=eff_layer_policy,
                moe_group_size=moe_group_size,
                dense_group_size=dense_group_size,
                resolved_device=resolved_device,
            )
            del w13_arr, w2_arr, spec

            b_w13_elems = int(moe_rec.pop("_backbone_w13_elems"))
            b_w2_elems = int(moe_rec.pop("_backbone_w2_elems"))
            b_bytes = int(moe_rec.pop("_backbone_bytes"))
            s_params = int(moe_rec.pop("_super_params"))
            moe_rec["super_expert_probe"] = probe_list

            shard_writer.add_arrays(moe_tensors, bf16_keys=moe_bf16_keys)
            del moe_tensors
            moe_orig_bytes += int(moe_rec["original_bf16_bytes"])
            moe_packed_bytes += int(moe_rec["packed_bytes"])
            moe_backbone_params += b_w13_elems + b_w2_elems
            moe_backbone_bytes += b_bytes
            moe_super_params += s_params

            w13_s = moe_rec["w13_sqnr_db"]
            w2_s = moe_rec["w2_sqnr_db"]
            if w13_s is not None and math.isfinite(w13_s) and b_w13_elems > 0:
                moe_w13_sqnr_num += float(b_w13_elems) * float(w13_s)
                moe_w13_sqnr_den += float(b_w13_elems)
            if w2_s is not None and math.isfinite(w2_s) and b_w2_elems > 0:
                moe_w2_sqnr_num += float(b_w2_elems) * float(w2_s)
                moe_w2_sqnr_den += float(b_w2_elems)
                if moe_w2_min_sqnr is None or float(w2_s) < moe_w2_min_sqnr:
                    moe_w2_min_sqnr = float(w2_s)

            if progress_callback is not None:
                progress_callback(
                    f"[MoE LUT5 {len(moe_layer_records) + 1}] {prefix} "
                    f"g={moe_group_size} supers={moe_rec['super_expert_ids']} "
                    f"bpw={moe_rec['backbone_effective_bpw']} w2_sqnr={w2_s}dB"
                )
            moe_layer_records.append(moe_rec)
            gc.collect()

        if super_expert_policy is not None:
            final_super_policy = super_expert_policy
        elif probed_super_indices:
            final_super_policy = SuperExpertPolicy(
                enabled=True,
                max_super_experts_per_layer=max(max_super_experts, 1),
                super_expert_indices=probed_super_indices,
            )
        else:
            final_super_policy = SuperExpertPolicy(enabled=False)

        # Classify non-MoE tensors with 100% Gold protection parity.
        selected_2d_entries: list[SafetensorEntry] = []
        embed_entries: list[SafetensorEntry] = []
        bitmap_linear_entries: list[SafetensorEntry] = []
        host_offload_ngram_entries: list[SafetensorEntry] = []
        skipped_records: list[dict[str, Any]] = []
        skipped_small_2d_prefixes: list[str] = []
        control_plane_skip_hints: list[str] = []
        layer_overrides: dict[str, LayerFormatSpec] = {}

        bitmap_spec = LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=16,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=256,
            sinq_absorbed=False,
            use_hadamard=False,
        )

        for entry in all_entries:
            if entry.name in moe_consumed:
                continue
            if _is_host_offload_ngram_tensor(entry.name):
                host_offload_ngram_entries.append(entry)
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "host_offload_ngram",
                        "reason": "host_offload_ngram",
                    }
                )
                continue
            if len(entry.shape) == 3 and _is_draft_head_tensor(entry.name):
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "mtp",
                        "reason": "mtp_3d_experts_bf16_lossless",
                    }
                )
                for suf in (
                    ".gate_up_proj",
                    ".down_proj",
                    ".gate_up_proj.weight",
                    ".down_proj.weight",
                    ".gate_and_up_proj",
                    ".gate_and_up_proj.weight",
                    ".w13_weight",
                    ".w2_weight",
                ):
                    if entry.name.endswith(suf):
                        control_plane_skip_hints.append(entry.name[: -len(suf)])
                        break
                continue
            if len(entry.shape) != 2:
                continue

            layer_type = classify_layer_name(entry.name)
            if skip_vision and layer_type == "vision":
                skipped_records.append(
                    {"tensor": entry.name, "layer_type": layer_type, "reason": "vision"}
                )
                continue
            if _is_control_plane_tensor(entry.name):
                is_router = _is_router_tensor(entry.name)
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "router" if is_router else "control_plane",
                        "reason": "router_control_plane" if is_router else "control_plane",
                    }
                )
                hint = _control_plane_skip_hint(entry.name)
                if hint is not None:
                    control_plane_skip_hints.append(hint)
                continue
            if min(entry.shape) < min_dim:
                if entry.name.endswith(".weight"):
                    skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
                continue
            if skip_patterns and _matches_skip_pattern(entry.name, skip_patterns):
                skipped_records.append(
                    {"tensor": entry.name, "layer_type": layer_type, "reason": "skip_pattern"}
                )
                continue

            is_draft = _is_draft_head_tensor(entry.name)
            if is_draft:
                draft_exp_prefix = _per_expert_2d_moe_prefix(entry.name)
                if draft_exp_prefix is not None:
                    skipped_records.append(
                        {
                            "tensor": entry.name,
                            "layer_type": "mtp",
                            "reason": "mtp_2d_experts_bf16_lossless",
                        }
                    )
                    control_plane_skip_hints.append(draft_exp_prefix)
                    continue

            if layer_type == "embed_or_head":
                if not all_bitmap_bf16 and is_draft:
                    if draft_quant_mode_norm in (
                        "none",
                        "bf16",
                        "off",
                        "unquantized",
                        "0",
                        "false",
                    ):
                        skipped_records.append(
                            {
                                "tensor": entry.name,
                                "layer_type": "mtp",
                                "reason": "mtp_bf16_lossless",
                            }
                        )
                        control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
                        continue
                    if draft_quant_mode_norm in (
                        "bitmap_bf16",
                        "bitmap",
                        "lossless",
                        "auto",
                        "1",
                        "true",
                    ):
                        layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                        if pack_embed_bitmap:
                            embed_entries.append(entry)
                        else:
                            skipped_records.append(
                                {
                                    "tensor": entry.name,
                                    "layer_type": layer_type,
                                    "reason": "embed_online_bitmap_bf16",
                                }
                            )
                        continue
                if all_bitmap_bf16 or embed_bitmap_bf16:
                    layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                    if all_bitmap_bf16 or pack_embed_bitmap:
                        embed_entries.append(entry)
                    else:
                        skipped_records.append(
                            {
                                "tensor": entry.name,
                                "layer_type": layer_type,
                                "reason": "embed_online_bitmap_bf16",
                            }
                        )
                else:
                    skipped_records.append(
                        {"tensor": entry.name, "layer_type": layer_type, "reason": "embed_or_head"}
                    )
                continue

            if all_bitmap_bf16:
                bitmap_linear_entries.append(entry)
                continue

            if is_draft:
                if draft_quant_mode_norm in (
                    "bitmap_bf16",
                    "bitmap",
                    "lossless",
                    "auto",
                    "1",
                    "true",
                ):
                    layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                    bitmap_linear_entries.append(entry)
                    continue
                if draft_quant_mode_norm in ("none", "bf16", "off", "unquantized", "0", "false"):
                    skipped_records.append(
                        {"tensor": entry.name, "layer_type": "mtp", "reason": "mtp_bf16_lossless"}
                    )
                    control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
                    continue

            if int(entry.shape[0]) % 16 != 0 or int(entry.shape[1]) % 64 != 0:
                if entry.name.endswith(".weight"):
                    skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": layer_type,
                        "reason": "unaligned_lut5_shape",
                    }
                )
                continue

            selected_2d_entries.append(entry)

        # Pack 2D Dense linear layers directly with ZERO SINQ (stream one tensor at a time).
        dense_records: list[dict[str, Any]] = []
        dense_params = 0
        dense_orig_bytes = 0
        dense_packed_bytes = 0
        dense_sqnr_num = 0.0
        dense_sqnr_den = 0.0

        for idx_2d, entry in enumerate(selected_2d_entries):
            ((_, w_mat),) = list(iter_loaded_safetensors([entry]))
            prefix = _strip_weight_suffix(entry.name)
            p = f"{prefix}." if prefix else ""
            rows, cols = int(w_mat.shape[0]), int(w_mat.shape[1])
            qm, qs, qsel, rs, sqnr_db = quantize_and_pack_lut5_2d(
                w_mat, group_size=dense_group_size, resolved_device=resolved_device
            )
            del w_mat

            layer_tensors = {
                f"{p}{TENSOR_SUFFIX_LUT5_MAG}": qm,
                f"{p}{TENSOR_SUFFIX_LUT5_SIGN}": qs,
                f"{p}{TENSOR_SUFFIX_LUT5_SEL}": qsel,
                f"{p}{TENSOR_SUFFIX_LUT5_ROW_SCALE}": rs,
            }
            p_b = int(qm.nbytes + qs.nbytes + qsel.nbytes + rs.nbytes)
            shard_writer.add_arrays(layer_tensors)
            del layer_tensors, qm, qs, qsel, rs

            n_p = rows * cols
            o_b = n_p * 2
            dense_params += n_p
            dense_orig_bytes += o_b
            dense_packed_bytes += p_b
            if math.isfinite(sqnr_db):
                dense_sqnr_num += float(n_p) * sqnr_db
                dense_sqnr_den += float(n_p)

            eff_bpw = (p_b * 8.0 / n_p) if n_p > 0 else 0.0
            dense_records.append(
                {
                    "tensor": entry.name,
                    "prefix": prefix,
                    "primitive": FormatPrimitive.LUT5_SEL.value,
                    "layer_type": classify_layer_name(entry.name),
                    "shape": [rows, cols],
                    "k_group": dense_group_size,
                    "num_params": n_p,
                    "effective_bpw": round(eff_bpw, 4),
                    "sqnr_db": _safe_round(sqnr_db, 3),
                    "sinq_used": False,
                    "sinq_absorbed": False,
                    "has_input_scale": False,
                    "original_bf16_bytes": o_b,
                    "packed_bytes": p_b,
                    "compression_ratio_vs_bf16": round(o_b / p_b, 4) if p_b > 0 else 0.0,
                }
            )
            if progress_callback is not None and (
                (idx_2d + 1) % 32 == 0 or idx_2d + 1 == len(selected_2d_entries)
            ):
                progress_callback(
                    f"[Dense LUT5 {idx_2d + 1}/{len(selected_2d_entries)}] {prefix} "
                    f"g={dense_group_size} bpw={eff_bpw:.3f} sqnr={_safe_round(sqnr_db, 2)}dB"
                )

        # Pack 0-ULP bitmap_bf16 throat layers (embed_tokens / lm_head / draft heads).
        embed_records: list[dict[str, Any]] = []
        embed_consumed_names: set[str] = set()
        embed_orig_bytes = 0
        embed_packed_bytes = 0
        for entry in embed_entries:
            ((_, emb_mat),) = list(iter_loaded_safetensors([entry]))
            emb_tensors, emb_rec = _export_bitmap_bf16_layer(
                entry.name, emb_mat, k_group=256, resolved_device=resolved_device
            )
            del emb_mat
            shard_writer.add_arrays(emb_tensors)
            del emb_tensors
            embed_records.append(emb_rec)
            embed_consumed_names.add(entry.name)
            embed_orig_bytes += int(emb_rec["original_bf16_bytes"])
            embed_packed_bytes += int(emb_rec["packed_bytes"])

        bitmap_linear_records: list[dict[str, Any]] = []
        bitmap_linear_consumed_names: set[str] = set()
        bitmap_linear_orig_bytes = 0
        bitmap_linear_packed_bytes = 0
        for entry in bitmap_linear_entries:
            ((_, lin_mat),) = list(iter_loaded_safetensors([entry]))
            lin_tensors, lin_rec = _export_bitmap_bf16_layer(
                entry.name, lin_mat, k_group=256, resolved_device=resolved_device
            )
            del lin_mat
            shard_writer.add_arrays(lin_tensors)
            del lin_tensors
            bitmap_linear_records.append(lin_rec)
            bitmap_linear_consumed_names.add(entry.name)
            bitmap_linear_orig_bytes += int(lin_rec["original_bf16_bytes"])
            bitmap_linear_packed_bytes += int(lin_rec["packed_bytes"])

        selected_2d_names = {e.name for e in selected_2d_entries}
        host_offload_ngram_names = {e.name for e in host_offload_ngram_entries}
        consumed_all = (
            moe_consumed
            | selected_2d_names
            | embed_consumed_names
            | bitmap_linear_consumed_names
            | host_offload_ngram_names
        )

        # Zero RMSNorm / up_proj mutation: every non-consumed tensor is raw passthrough!
        passthrough_gpu_resident_bytes = 0
        raw_gpu_passthrough_count = 0
        for entry in all_entries:
            if entry.name in consumed_all:
                continue
            shard_writer.add_passthrough(entry.name, entry)
            passthrough_gpu_resident_bytes += int(entry.data_offsets[1] - entry.data_offsets[0])
            raw_gpu_passthrough_count += 1

        host_offload_ngram_bytes, host_offload_ngram_tensor_names, ple_fp8_report = (
            _ple_fp8.write_host_offload_ngram_entries(
                host_offload_ngram_entries,
                shard_writer,
                ple_dtype=ple_dtype_norm,
                max_shard_bytes=max_shard_bytes,
                device=resolved_device,
                progress_callback=progress_callback,
            )
        )

        weights_files, weights_index_file, total_checkpoint_tensor_bytes, weight_map = (
            shard_writer.finalize()
        )
    except Exception:
        shard_writer.cleanup()
        raise

    # Record explicit per-layer MoE `LUT5_SEL` overrides (e.g. g=64 MoE vs g=32 Dense).
    moe_spec = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        scale_granularity=(
            ScaleGranularity.GROUP_64 if moe_group_size == 64 else ScaleGranularity.GROUP_32
        ),
        k_group=moe_group_size,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    if not all_bitmap_bf16:
        for moe_rec in moe_layer_records:
            layer_overrides[str(moe_rec["prefix"])] = moe_spec

    raw_skip_hints: list[str] = []
    if skip_vision:
        raw_skip_hints.extend(
            ["visual", "vision_tower", "embed_vision", "audio_tower", "embed_audio"]
        )
    if not (all_bitmap_bf16 or embed_bitmap_bf16):
        raw_skip_hints.extend(["embed_tokens", "lm_head"])
    raw_skip_hints.append("router")
    if host_offload_ngram_entries:
        raw_skip_hints.append("ngram_embedding")
    raw_skip_hints.extend(control_plane_skip_hints)
    if skip_patterns:
        raw_skip_hints.extend(str(p) for p in skip_patterns)
    raw_skip_hints.extend(skipped_small_2d_prefixes)
    skip_layer_hints = list(dict.fromkeys(raw_skip_hints))

    weights_filename = weights_index_file if weights_index_file is not None else weights_files[0]
    host_offload_ngram_shards = (
        sorted({weight_map[t] for t in host_offload_ngram_tensor_names if t in weight_map})
        if host_offload_ngram_tensor_names
        else []
    )
    gpu_resident_bytes = total_checkpoint_tensor_bytes - host_offload_ngram_bytes
    passthrough_count = raw_gpu_passthrough_count + len(host_offload_ngram_tensor_names)

    default_spec = (
        bitmap_spec
        if all_bitmap_bf16
        else LayerFormatSpec(
            primitive=FormatPrimitive.LUT5_SEL,
            logical_bits=5,
            scale_granularity=(
                ScaleGranularity.GROUP_32 if dense_group_size == 32 else ScaleGranularity.GROUP_64
            ),
            k_group=dense_group_size,
            sinq_absorbed=False,
            use_hadamard=False,
        )
    )

    recipe_name = "bitloom_gold_v3_bitmap_bf16" if all_bitmap_bf16 else "bitloom_gold_v3_lut5_sel"
    config = BitLoomConfig(
        format_version=FORMAT_VERSION_V3,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=default_spec,
        layer_overrides=layer_overrides,
        super_expert_policy=final_super_policy,
        metadata={
            "source_path": str(src_path),
            "format_version": FORMAT_VERSION_V3,
            "gold_version": "3.0",
            "recipe": recipe_name,
            "lut5_codebook_sha256": LUT5_CODEBOOK_SHA256,
            "lut5_dense_group_size": dense_group_size,
            "lut5_moe_group_size": moe_group_size,
            "all_bitmap_bf16": bool(all_bitmap_bf16),
            "online_packing": False,
            "use_sinq": False,
            "sinq_iters": 0,
            "k_group": dense_group_size if not all_bitmap_bf16 else 256,
            "lm_head_bitmap_bf16": bool(all_bitmap_bf16 or embed_bitmap_bf16),
            "draft_quant_mode": str(draft_quant_mode),
            "quantize_multimodal_towers": not bool(skip_vision),
            "pack_device": resolved_device,
            "weights_file": weights_filename,
            "weights_files": weights_files,
            **(
                {"weights_index_file": weights_index_file} if weights_index_file is not None else {}
            ),
            "weights_format": "safetensors",
            "packed_moe_layers": len(moe_layer_records),
            "packed_dense_layers": len(dense_records),
            "packed_bitmap_embed_layers": len(embed_records),
            "packed_bitmap_linear_layers": len(bitmap_linear_records),
            "passthrough_tensors": passthrough_count,
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_ngram_bytes": host_offload_ngram_bytes,
            "host_offload_ngram_tensors": len(host_offload_ngram_tensor_names),
            **(
                {"host_offload_ngram_shards": host_offload_ngram_shards}
                if host_offload_ngram_shards
                else {}
            ),
            **_ple_fp8.ple_fp8_config_metadata(ple_fp8_report),
            **({"skip_layers": skip_layer_hints} if skip_layer_hints else {}),
        },
    )
    (dst_path / "bitloom_config.json").write_text(config.to_json() + "\n", encoding="utf-8")

    out_hf_config = (
        _ple_fp8.apply_ple_fp8_hf_config(hf_config) if ple_fp8_report is not None else hf_config
    )
    _copy_hf_auxiliary_files(
        src_path,
        dst_path,
        hf_config=out_hf_config,
        bitloom_config=config,
    )

    bitmap_linear_params = sum(int(r["num_params"]) for r in bitmap_linear_records)
    embed_params = sum(int(r["num_params"]) for r in embed_records)
    total_orig_bytes = (
        moe_orig_bytes + dense_orig_bytes + embed_orig_bytes + bitmap_linear_orig_bytes
    )
    total_packed_bytes = (
        moe_packed_bytes + dense_packed_bytes + embed_packed_bytes + bitmap_linear_packed_bytes
    )
    total_quant_params = (
        moe_backbone_params + moe_super_params + dense_params + embed_params + bitmap_linear_params
    )
    lossy_params = moe_backbone_params + dense_params
    lossy_bytes = moe_backbone_bytes + dense_packed_bytes
    lossy_bpw = round((lossy_bytes * 8.0) / lossy_params, 4) if lossy_params > 0 else 0.0

    peak_gpu_mib: float | None = None
    if torch_dev_for_mem is not None:
        import torch  # noqa: PLC0415

        peak_gpu_mib = round(torch.cuda.max_memory_allocated(torch_dev_for_mem) / (1024**2), 2)

    manifest: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "format_version": FORMAT_VERSION_V3,
        "gold_version": "3.0",
        "recipe": recipe_name,
        "lut5_codebook_sha256": LUT5_CODEBOOK_SHA256,
        "lut5_dense_group_size": dense_group_size,
        "lut5_moe_group_size": moe_group_size,
        "all_bitmap_bf16": bool(all_bitmap_bf16),
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_filename,
        "weights_files": weights_files,
        "weights_index_file": weights_index_file,
        "weights_format": "safetensors",
        "max_shard_size_gb": float(max_shard_size_gb),
        "host_offload_ngram_shards": host_offload_ngram_shards,
        **(
            {"ple_fp8": {k: v for k, v in ple_fp8_report.items() if k != "tensor_names"}}
            if ple_fp8_report is not None
            else {}
        ),
        "online_packing": False,
        "logical_bits": 16 if all_bitmap_bf16 else 5,
        "use_sinq": False,
        "k_group": dense_group_size if not all_bitmap_bf16 else 256,
        "max_super_experts": 0 if all_bitmap_bf16 else max_super_experts,
        "lm_head_bitmap_bf16": bool(all_bitmap_bf16 or embed_bitmap_bf16),
        "draft_quant_mode": str(draft_quant_mode),
        "pack_device": resolved_device,
        "peak_gpu_memory_mib": peak_gpu_mib,
        "summary": {
            "packed_moe_layers": len(moe_layer_records),
            "packed_dense_layers": len(dense_records),
            "packed_bitmap_embed_layers": len(embed_records),
            "packed_bitmap_linear_layers": len(bitmap_linear_records),
            "skipped_2d_layers": len(skipped_records),
            "passthrough_tensors": passthrough_count,
            "host_offload_ngram_tensors": len(host_offload_ngram_tensor_names),
            **_ple_fp8.ple_fp8_manifest_summary(ple_fp8_report),
            "moe_backbone_params": moe_backbone_params,
            "moe_super_params": moe_super_params,
            "dense_params": dense_params,
            "bitmap_linear_params": bitmap_linear_params,
            "total_packed_params": total_quant_params,
            "lossy_bpw": lossy_bpw,
            "moe_w13_weighted_sqnr_db": (
                _safe_round(moe_w13_sqnr_num / moe_w13_sqnr_den, 3)
                if moe_w13_sqnr_den > 0.0
                else None
            ),
            "moe_w2_weighted_sqnr_db": (
                _safe_round(moe_w2_sqnr_num / moe_w2_sqnr_den, 3) if moe_w2_sqnr_den > 0.0 else None
            ),
            "moe_w2_min_sqnr_db": _safe_round(moe_w2_min_sqnr, 3),
            "moe_effective_bpw": (
                round((moe_packed_bytes * 8.0) / (moe_orig_bytes / 2.0), 4)
                if moe_orig_bytes > 0
                else None
            ),
            "moe_backbone_effective_bpw": (
                round((moe_backbone_bytes * 8.0) / moe_backbone_params, 4)
                if moe_backbone_params > 0
                else None
            ),
            "dense_weighted_sqnr_db": (
                _safe_round(dense_sqnr_num / dense_sqnr_den, 3) if dense_sqnr_den > 0.0 else None
            ),
            "moe_original_bf16_bytes": moe_orig_bytes,
            "moe_packed_bytes": moe_packed_bytes,
            "dense_original_bf16_bytes": dense_orig_bytes,
            "dense_packed_bytes": dense_packed_bytes,
            "embed_original_bf16_bytes": embed_orig_bytes,
            "embed_packed_bytes": embed_packed_bytes,
            "bitmap_linear_original_bf16_bytes": bitmap_linear_orig_bytes,
            "bitmap_linear_packed_bytes": bitmap_linear_packed_bytes,
            "passthrough_gpu_resident_bytes": passthrough_gpu_resident_bytes,
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_ngram_bytes": host_offload_ngram_bytes,
            "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
            "original_bf16_bytes": total_orig_bytes,
            "packed_bytes": total_packed_bytes,
            "effective_packed_bpw": (
                round((total_packed_bytes * 8.0) / total_quant_params, 4)
                if total_quant_params > 0
                else 0.0
            ),
            "compression_ratio_vs_bf16": (
                round(total_orig_bytes / total_packed_bytes, 4) if total_packed_bytes > 0 else 0.0
            ),
        },
        "moe_layers": moe_layer_records,
        "dense_layers": dense_records,
        "bitmap_embed_layers": embed_records,
        "bitmap_linear_layers": bitmap_linear_records,
        "skipped": skipped_records,
    }
    (dst_path / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "export_packed_lut5_moe_layer",
    "pack_gold_lut5_sel_checkpoint",
    "pack_lut5_sel_arrays_numpy",
    "quantize_and_pack_lut5_2d",
    "quantize_and_pack_lut5_3d",
    "quantize_lut5_sel_numpy",
]
