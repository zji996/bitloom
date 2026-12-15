"""Per-expert MoE 3D/2D GPU/CPU packing and layer export helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from bitloom_core.format_v2 import ESCAPE_V2_PAGE_BLOCKS, pad_varstream_bytes
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
    VALID_K_GROUPS,
    SuperExpertPolicy,
)

from bitloom_packer.encoders._format_v2_np import (
    build_hierarchical_offsets_numpy,
    offsets_to_flat_numpy,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    DEFAULT_GOLD_V2_SINQ_TOL,
    _extract_bf16_as_f32_numpy,
    _is_torch_tensor,
    _tensor_shape_2d,
    _tensor_shape_3d,
    resolve_super_expert_ids,
)
from bitloom_packer.encoders.checkpoint import (
    _pack_codes_6bit_numpy,
    _torch_u32_to_numpy,
    _unpack_codes_6bit_numpy,
    export_packed_layer,
    pack_escape_int7_v2_numpy,
    resolve_pack_device,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
    allocate_escape_v2_nonlinear_numpy,
    allocate_escape_v2_nonlinear_torch,
    quantize_escape_rd_waterfill_torch,
    solve_moe_pair_target_bpw,
)
from bitloom_packer.safetensors_io import round_f32_to_bf16
from bitloom_packer.transforms.sinq import sinq_normalize


def _pack_backbone_3d_gpu(
    weights_3d: Any,
    expert_ids: tuple[int, ...],
    *,
    n_rows: int,
    k_cols: int,
    logical_bits: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    resolved_device: str,
    escape_value_bits: int = 8,
    rd_waterfill: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        _unpack_codes_6bit_torch,
        pack_escape_int6_for_gpu,
    )
    from bitloom_kernels.quantize import (  # noqa: PLC0415
        online_pack_escape_int6,
        sinq_normalize_torch,
    )

    words_per_block = k_group // 8
    num_kb = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    empty_ev_dt = np.uint8 if escape_value_bits == 6 else np.int8
    if not expert_ids:
        return (
            np.empty((0, n_rows, num_kb, words_per_block), dtype=np.uint32),
            np.empty((0,), dtype=empty_ev_dt),
            np.empty((0,), dtype=np.uint32),
            np.empty((0, n_rows), dtype=np.float32),
            None,
            0,
        )

    torch_dev = torch.device(resolved_device)
    is_pt = _is_torch_tensor(weights_3d)
    mp_list: list[np.ndarray] = []
    ev_list: list[np.ndarray] = []
    bo_parts: list[np.ndarray] = []
    rs_list: list[np.ndarray] = []
    is_list: list[np.ndarray | None] = []
    esc_cursor = 0

    with torch.no_grad():
        for eid in expert_ids:
            if is_pt:
                w_e_gpu = weights_3d[eid].detach().to(device=torch_dev)
            else:
                w_e_np = np.ascontiguousarray(weights_3d[eid], dtype=np.float32)
                w_e_gpu = torch.as_tensor(w_e_np, dtype=torch.float32, device=torch_dev)

            if rd_waterfill and n_rows > 0 and k_cols > 0:
                w_f32 = w_e_gpu.to(dtype=torch.float32)
                if use_sinq:
                    _, _, col_scales = sinq_normalize_torch(w_f32, num_iters=sinq_iters)
                    is_bf16 = col_scales.to(torch.bfloat16)
                    eff_col = is_bf16.to(torch.float32)
                    is_e = (
                        None
                        if bool(
                            torch.allclose(eff_col, torch.ones_like(eff_col), rtol=1e-5, atol=1e-6)
                        )
                        else is_bf16
                    )
                else:
                    eff_col = torch.ones((k_cols,), dtype=torch.float32, device=torch_dev)
                    is_e = None
                q_e, fused_rs = quantize_escape_rd_waterfill_torch(
                    w_f32,
                    eff_col,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    escape_value_bits=escape_value_bits,
                )
                packed_e = pack_escape_int6_for_gpu(
                    q_e,
                    fused_rs,
                    logical_bits=logical_bits,
                    k_group=k_group,
                    escape_value_bits=escape_value_bits,
                )
            else:
                packed_e, is_e = online_pack_escape_int6(
                    w_e_gpu,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    escape_value_bits=escape_value_bits,
                )
            mp_list.append(_torch_u32_to_numpy(packed_e.main_plane))
            bo_np = _torch_u32_to_numpy(packed_e.block_escape_offsets).astype(np.int64)
            e_esc = int(bo_np[-1])
            if escape_value_bits == 6:
                if e_esc > 0:
                    codes_np = (
                        _unpack_codes_6bit_torch(packed_e.escape_values, e_esc)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.uint8, copy=True)
                    )
                    ev_list.append(codes_np)
            else:
                ev_np = packed_e.escape_values.detach().cpu().numpy().astype(np.int8, copy=True)
                ev_list.append(ev_np)
            bo_parts.append(bo_np[:-1] + esc_cursor)
            esc_cursor += e_esc
            rs_list.append(packed_e.row_scale.detach().cpu().numpy().astype(np.float32, copy=True))
            if is_e is not None:
                is_list.append(
                    is_e.detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True)
                )
            else:
                is_list.append(None)
            del w_e_gpu, packed_e, is_e

    main_plane = np.ascontiguousarray(np.stack(mp_list, axis=0), dtype=np.uint32)
    if esc_cursor > 0:
        if escape_value_bits == 6:
            all_codes = np.ascontiguousarray(np.concatenate(ev_list, axis=0), dtype=np.uint8)
            escape_values = np.frombuffer(_pack_codes_6bit_numpy(all_codes), dtype=np.uint8).copy()
        else:
            escape_values = np.ascontiguousarray(np.concatenate(ev_list, axis=0), dtype=np.int8)
    else:
        escape_values = np.empty((0,), dtype=empty_ev_dt)
    sentinel = np.array([esc_cursor], dtype=np.int64)
    block_offsets = np.ascontiguousarray(
        np.concatenate([*bo_parts, sentinel], axis=0), dtype=np.uint32
    )
    row_scale = np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32)

    input_scale: np.ndarray | None = None
    if any(sc is not None for sc in is_list):
        ones_is = np.ones((k_cols,), dtype=np.float32)
        input_scale = np.ascontiguousarray(
            np.stack([sc if sc is not None else ones_is for sc in is_list], axis=0),
            dtype=np.float32,
        )

    return main_plane, escape_values, block_offsets, row_scale, input_scale, esc_cursor


def _pack_backbone_3d_cpu(
    weights_3d: Any,
    expert_ids: tuple[int, ...],
    *,
    n_rows: int,
    k_cols: int,
    logical_bits: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    escape_value_bits: int = 8,
    rd_waterfill: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    words_per_block = k_group // 8
    num_kb = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    empty_ev_dt = np.uint8 if escape_value_bits == 6 else np.int8
    if not expert_ids:
        return (
            np.empty((0, n_rows, num_kb, words_per_block), dtype=np.uint32),
            np.empty((0,), dtype=empty_ev_dt),
            np.empty((0,), dtype=np.uint32),
            np.empty((0, n_rows), dtype=np.float32),
            None,
            0,
        )

    is_pt = _is_torch_tensor(weights_3d)
    mp_list: list[np.ndarray] = []
    ev_list: list[np.ndarray] = []
    bo_parts: list[np.ndarray] = []
    rs_list: list[np.ndarray] = []
    is_list: list[np.ndarray | None] = []
    esc_cursor = 0

    for eid in expert_ids:
        if is_pt:
            w_e = weights_3d[eid].detach().float().cpu().numpy()
        else:
            w_e = np.asarray(weights_3d[eid], dtype=np.float32)
        exp = export_packed_layer(
            f"e{eid}.weight",
            w_e,
            logical_bits=logical_bits,
            escape_target=escape_target,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            k_group=k_group,
            sinq_absorbed=False,
            device="cpu",
            escape_value_bits=escape_value_bits,
            rd_waterfill=rd_waterfill,
        )
        p = exp.prefix
        mp_list.append(exp.tensors[f"{p}.{TENSOR_SUFFIX_MAIN_PLANE}"])
        ev_np = exp.tensors[f"{p}.{TENSOR_SUFFIX_ESCAPE_VALUES}"]
        bo_np = exp.tensors[f"{p}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"].astype(np.int64)
        e_esc = int(bo_np[-1])
        if escape_value_bits == 6:
            if e_esc > 0:
                ev_list.append(_unpack_codes_6bit_numpy(ev_np.tobytes(), e_esc))
        else:
            ev_list.append(ev_np)
        bo_parts.append(bo_np[:-1] + esc_cursor)
        esc_cursor += e_esc
        rs_list.append(exp.tensors[f"{p}.{TENSOR_SUFFIX_ROW_SCALE}"])

        is_key = f"{p}.{TENSOR_SUFFIX_INPUT_SCALE}"
        if is_key in exp.tensors:
            is_cand = exp.tensors[is_key]
            if not bool(np.allclose(is_cand, 1.0, rtol=1e-5, atol=1e-6)):
                is_list.append(is_cand)
            else:
                is_list.append(None)
        else:
            is_list.append(None)

    main_plane = np.ascontiguousarray(np.stack(mp_list, axis=0), dtype=np.uint32)
    if esc_cursor > 0:
        if escape_value_bits == 6:
            all_codes = np.ascontiguousarray(np.concatenate(ev_list, axis=0), dtype=np.uint8)
            escape_values = np.frombuffer(_pack_codes_6bit_numpy(all_codes), dtype=np.uint8).copy()
        else:
            escape_values = np.ascontiguousarray(np.concatenate(ev_list, axis=0), dtype=np.int8)
    else:
        escape_values = np.empty((0,), dtype=empty_ev_dt)
    sentinel = np.array([esc_cursor], dtype=np.int64)
    block_offsets = np.ascontiguousarray(
        np.concatenate([*bo_parts, sentinel], axis=0), dtype=np.uint32
    )
    row_scale = np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32)

    input_scale: np.ndarray | None = None
    if any(sc is not None for sc in is_list):
        ones_is = np.ones((k_cols,), dtype=np.float32)
        input_scale = np.ascontiguousarray(
            np.stack([sc if sc is not None else ones_is for sc in is_list], axis=0),
            dtype=np.float32,
        )

    return main_plane, escape_values, block_offsets, row_scale, input_scale, esc_cursor


def _pack_shared_2d(
    weight_2d: Any,
    *,
    logical_bits: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    resolved_device: str,
    escape_value_bits: int = 8,
    rd_waterfill: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415
        from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
        from bitloom_kernels.quantize import (  # noqa: PLC0415
            online_pack_escape_int6,
            sinq_normalize_torch,
        )

        torch_dev = torch.device(resolved_device)
        with torch.no_grad():
            if _is_torch_tensor(weight_2d):
                w_gpu = weight_2d.detach().to(device=torch_dev)
            else:
                w_gpu = torch.as_tensor(
                    np.ascontiguousarray(weight_2d, dtype=np.float32),
                    dtype=torch.float32,
                    device=torch_dev,
                )
            if rd_waterfill and int(w_gpu.shape[0]) > 0 and int(w_gpu.shape[1]) > 0:
                w_f32 = w_gpu.to(dtype=torch.float32)
                if use_sinq:
                    _, _, col_scales = sinq_normalize_torch(w_f32, num_iters=sinq_iters)
                    is_bf16 = col_scales.to(torch.bfloat16)
                    eff_col = is_bf16.to(torch.float32)
                    is_s = (
                        None
                        if bool(
                            torch.allclose(eff_col, torch.ones_like(eff_col), rtol=1e-5, atol=1e-6)
                        )
                        else is_bf16
                    )
                else:
                    eff_col = torch.ones(
                        (int(w_f32.shape[1]),), dtype=torch.float32, device=torch_dev
                    )
                    is_s = None
                q_s, fused_rs = quantize_escape_rd_waterfill_torch(
                    w_f32,
                    eff_col,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    escape_value_bits=escape_value_bits,
                )
                packed_s = pack_escape_int6_for_gpu(
                    q_s,
                    fused_rs,
                    logical_bits=logical_bits,
                    k_group=k_group,
                    escape_value_bits=escape_value_bits,
                )
            else:
                packed_s, is_s = online_pack_escape_int6(
                    w_gpu,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    escape_value_bits=escape_value_bits,
                )
            mp = _torch_u32_to_numpy(packed_s.main_plane)
            ev_dt = np.uint8 if escape_value_bits == 6 else np.int8
            ev = packed_s.escape_values.detach().cpu().numpy().astype(ev_dt, copy=True)
            bo = _torch_u32_to_numpy(packed_s.block_escape_offsets)
            rs = packed_s.row_scale.detach().cpu().numpy().astype(np.float32, copy=True)
            isc = (
                is_s.detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True)
                if is_s is not None
                else None
            )
            del w_gpu, packed_s, is_s
            return mp, ev, bo, rs, isc

    w_np = (
        weight_2d.detach().float().cpu().numpy()
        if _is_torch_tensor(weight_2d)
        else np.asarray(weight_2d, dtype=np.float32)
    )
    exp = export_packed_layer(
        "shared.weight",
        w_np,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        k_group=k_group,
        sinq_absorbed=False,
        device="cpu",
        escape_value_bits=escape_value_bits,
        rd_waterfill=rd_waterfill,
    )
    p = exp.prefix
    is_key = f"{p}.{TENSOR_SUFFIX_INPUT_SCALE}"
    isc = None
    if is_key in exp.tensors and not bool(
        np.allclose(exp.tensors[is_key], 1.0, rtol=1e-5, atol=1e-6)
    ):
        isc = exp.tensors[is_key]
    return (
        exp.tensors[f"{p}.{TENSOR_SUFFIX_MAIN_PLANE}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_ESCAPE_VALUES}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_ROW_SCALE}"],
        isc,
    )


def _sinq_normalize_torch_early_stop(
    weight: Any,
    *,
    num_iters: int = 8,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
    tol: float = 0.0,
    min_iters: int = 2,
    recenter_scales: bool | str = "auto",
) -> tuple[Any, Any, Any]:
    """GPU SINQ normalization aligned with W082 CPU ``sinq_normalize``."""
    from bitloom_kernels.quantize import sinq_normalize_torch  # noqa: PLC0415

    res = sinq_normalize_torch(
        weight,
        num_iters=num_iters,
        eps=eps,
        rel_eps=rel_eps,
        tol=tol,
        min_iters=min_iters,
        recenter_scales=recenter_scales,  # type: ignore[arg-type]
    )
    return res.normalized, res.row_scales, res.col_scales


def _sqnr_db_from_powers(sig_power: float, err_power: float) -> float | None:
    if sig_power <= 0.0:
        return float("inf") if err_power <= 0.0 else 0.0
    if err_power <= 0.0:
        return float("inf")
    return 10.0 * math.log10(sig_power / err_power)


def _pack_backbone_3d_v2_gpu(
    weights_3d: Any,
    expert_ids: tuple[int, ...],
    *,
    n_rows: int,
    k_cols: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    sinq_tol: float,
    k_group: int,
    resolved_device: str,
    rd_waterfill: bool = True,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    return_stats: bool = False,
) -> Any:
    """Pack 3D MoE backbone experts into Format v2 (``escape_int7_v2``) using GPU quantization."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.quantize import (  # noqa: PLC0415
        _quantize_to_escape_grid_torch,
        compute_escape_step_sizes_torch,
    )

    words_per_block = k_group // 8
    num_kb = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    if not expert_ids:
        empty_res = (
            np.empty((0, n_rows, num_kb, words_per_block), dtype=np.uint32),
            np.zeros((4,), dtype=np.uint8),
            np.zeros((1,), dtype=np.uint32),
            np.zeros((1,), dtype=np.uint16),
            np.empty((0, n_rows), dtype=np.float32),
            None,
            0,
        )
        if return_stats:
            return (*empty_res, {"sqnr_db": None, "mode_counts": (0, 0, 0)})
        return empty_res

    torch_dev = torch.device(resolved_device)
    is_pt = _is_torch_tensor(weights_3d)
    mp_list: list[np.ndarray] = []
    ev_parts: list[np.ndarray] = []
    blk_len_parts: list[np.ndarray] = []
    blk_mode_parts: list[np.ndarray] = []
    rs_list: list[np.ndarray] = []
    is_list: list[np.ndarray | None] = []
    total_escapes = 0
    total_sig_power = 0.0
    total_err_power = 0.0

    with torch.no_grad():
        for eid in expert_ids:
            if is_pt:
                w_f32 = weights_3d[eid].detach().to(device=torch_dev, dtype=torch.float32)
            else:
                w_e_np = np.ascontiguousarray(weights_3d[eid], dtype=np.float32)
                w_f32 = torch.as_tensor(w_e_np, dtype=torch.float32, device=torch_dev)

            if use_sinq and n_rows > 0 and k_cols > 0:
                work_gpu, row_scales_gpu, col_scales = _sinq_normalize_torch_early_stop(
                    w_f32, num_iters=sinq_iters, tol=sinq_tol
                )
                is_bf16 = col_scales.to(torch.bfloat16)
                eff_col = is_bf16.to(torch.float32)
                is_e = (
                    None
                    if bool(torch.allclose(eff_col, torch.ones_like(eff_col), rtol=1e-5, atol=1e-6))
                    else is_bf16
                )
            else:
                work_gpu = w_f32
                row_scales_gpu = torch.ones((n_rows,), dtype=torch.float32, device=torch_dev)
                eff_col = torch.ones((k_cols,), dtype=torch.float32, device=torch_dev)
                is_e = None

            if rd_waterfill and n_rows > 0 and k_cols > 0:
                q_e, fused_rs = allocate_escape_v2_nonlinear_torch(
                    w_f32,
                    eff_col,
                    k_group=k_group,
                    escape_target=escape_target,
                    target_bpw=target_bpw,
                    outlier_guard_ratio=outlier_guard_ratio,
                )
            else:
                step_sizes = compute_escape_step_sizes_torch(work_gpu.abs(), 120, escape_target)
                q_f, _ = _quantize_to_escape_grid_torch(
                    work_gpu / step_sizes.unsqueeze(1),
                    logical_bits=7,
                    escape_value_bits=6,
                )
                q_e = q_f.to(torch.int8)
                fused_rs = (row_scales_gpu * step_sizes).to(torch.float32)

            if n_rows > 0 and k_cols > 0:
                recon_gpu = (q_e.to(torch.float32) * fused_rs.unsqueeze(1)) * eff_col.unsqueeze(0)
                diff_gpu = w_f32 - recon_gpu
                total_sig_power += float(torch.sum(w_f32 * w_f32, dtype=torch.float64).item())
                total_err_power += float(torch.sum(diff_gpu * diff_gpu, dtype=torch.float64).item())
                del recon_gpu, diff_gpu

            q_np = q_e.detach().cpu().numpy()
            rs_np = fused_rs.detach().cpu().numpy().astype(np.float32, copy=True)
            is_np = (
                is_e.detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True)
                if is_e is not None
                else None
            )
            del w_f32, work_gpu, row_scales_gpu, eff_col, q_e, fused_rs, is_e

            pack_e = pack_escape_int7_v2_numpy(q_np, k_group=k_group)
            mp_e = (
                np.frombuffer(pack_e.main_plane, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(n_rows, num_kb, words_per_block)
                if (n_rows > 0 and k_cols > 0)
                else np.empty((n_rows, 0, words_per_block), dtype=np.uint32)
            )
            flat_e, modes_e = offsets_to_flat_numpy(pack_e.block_offsets)
            assert modes_e is not None
            logical_len_e = int(flat_e[-1])
            mp_list.append(mp_e)
            if logical_len_e > 0:
                ev_parts.append(
                    np.frombuffer(pack_e.escape_values, dtype=np.uint8)[:logical_len_e].copy()
                )
            blk_len_parts.append(np.diff(flat_e))
            blk_mode_parts.append(modes_e)
            rs_list.append(rs_np)
            is_list.append(is_np)
            total_escapes += pack_e.num_escapes

    main_plane = np.ascontiguousarray(np.stack(mp_list, axis=0), dtype=np.uint32)
    raw_ev = np.concatenate(ev_parts, axis=0) if ev_parts else np.empty((0,), dtype=np.uint8)
    escape_values = np.frombuffer(pad_varstream_bytes(raw_ev.tobytes()), dtype=np.uint8).copy()
    all_blk_lens = (
        np.concatenate(blk_len_parts, axis=0) if blk_len_parts else np.empty((0,), dtype=np.int64)
    )
    all_blk_modes = (
        np.concatenate(blk_mode_parts, axis=0) if blk_mode_parts else np.empty((0,), dtype=np.uint8)
    )
    _, offset_page_bases, offset_local_u16 = build_hierarchical_offsets_numpy(
        all_blk_lens,
        page_blocks=ESCAPE_V2_PAGE_BLOCKS,
        blk_modes=all_blk_modes,
    )
    row_scale = np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32)

    input_scale: np.ndarray | None = None
    if any(sc is not None for sc in is_list):
        ones_is = np.ones((k_cols,), dtype=np.float32)
        input_scale = np.ascontiguousarray(
            np.stack([sc if sc is not None else ones_is for sc in is_list], axis=0),
            dtype=np.float32,
        )

    out_tuple = (
        main_plane,
        escape_values,
        offset_page_bases,
        offset_local_u16,
        row_scale,
        input_scale,
        total_escapes,
    )
    if return_stats:
        mode_counts = (
            int(np.sum(all_blk_modes == 0)),
            int(np.sum(all_blk_modes == 1)),
            int(np.sum(all_blk_modes == 2)),
        )
        sqnr_db = (
            _sqnr_db_from_powers(total_sig_power, total_err_power)
            if (n_rows > 0 and k_cols > 0)
            else None
        )
        return (*out_tuple, {"sqnr_db": sqnr_db, "mode_counts": mode_counts})
    return out_tuple


def _pack_backbone_3d_v2_cpu(
    weights_3d: Any,
    expert_ids: tuple[int, ...],
    *,
    n_rows: int,
    k_cols: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    sinq_tol: float,
    k_group: int,
    rd_waterfill: bool = True,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    return_stats: bool = False,
) -> Any:
    """Pack 3D MoE backbone experts into Format v2 (``escape_int7_v2``) on CPU."""
    words_per_block = k_group // 8
    num_kb = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    if not expert_ids:
        empty_res = (
            np.empty((0, n_rows, num_kb, words_per_block), dtype=np.uint32),
            np.zeros((4,), dtype=np.uint8),
            np.zeros((1,), dtype=np.uint32),
            np.zeros((1,), dtype=np.uint16),
            np.empty((0, n_rows), dtype=np.float32),
            None,
            0,
        )
        if return_stats:
            return (*empty_res, {"sqnr_db": None, "mode_counts": (0, 0, 0)})
        return empty_res

    is_pt = _is_torch_tensor(weights_3d)
    mp_list: list[np.ndarray] = []
    ev_parts: list[np.ndarray] = []
    blk_len_parts: list[np.ndarray] = []
    blk_mode_parts: list[np.ndarray] = []
    rs_list: list[np.ndarray] = []
    is_list: list[np.ndarray | None] = []
    total_escapes = 0
    total_sig_power = 0.0
    total_err_power = 0.0

    for eid in expert_ids:
        if is_pt:
            w_e = weights_3d[eid].detach().float().cpu().numpy()
        else:
            w_e = np.asarray(weights_3d[eid], dtype=np.float32)

        if use_sinq and n_rows > 0 and k_cols > 0:
            sinq = sinq_normalize(w_e, num_iters=sinq_iters, tol=sinq_tol)
            is_bf16 = round_f32_to_bf16(sinq.col_scales)
            eff_col = is_bf16
            is_np = None if bool(np.allclose(eff_col, 1.0, rtol=1e-5, atol=1e-6)) else is_bf16
            sinq_res = sinq
        else:
            eff_col = np.ones((k_cols,), dtype=np.float32)
            is_np = None
            sinq_res = None

        if rd_waterfill and n_rows > 0 and k_cols > 0:
            q_np, rs_np = allocate_escape_v2_nonlinear_numpy(
                w_e,
                eff_col,
                k_group=k_group,
                escape_target=escape_target,
                target_bpw=target_bpw,
                outlier_guard_ratio=outlier_guard_ratio,
            )
            recon_np = (q_np.astype(np.float32) * rs_np[:, None]) * eff_col[None, :]
            w64 = w_e.astype(np.float64)
            diff64 = w64 - recon_np.astype(np.float64)
            total_sig_power += float(np.sum(w64 * w64))
            total_err_power += float(np.sum(diff64 * diff64))
            pack_e = pack_escape_int7_v2_numpy(q_np, k_group=k_group)
        else:
            exp = export_packed_layer(
                f"e{eid}.weight",
                w_e,
                logical_bits=7,
                escape_target=escape_target,
                use_sinq=use_sinq,
                sinq_iters=sinq_iters,
                k_group=k_group,
                sinq_result=sinq_res,
                sinq_absorbed=False,
                device="cpu",
                escape_value_bits=6,
                rd_waterfill=False,
                format_version=FORMAT_VERSION_V2,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpw=target_bpw,
            )
            p = exp.prefix
            rs_np = exp.tensors[f"{p}.{TENSOR_SUFFIX_ROW_SCALE}"]
            pack_e = exp.pack
            if n_rows > 0 and k_cols > 0:
                w64 = w_e.astype(np.float64)
                sig_e = float(np.sum(w64 * w64))
                total_sig_power += sig_e
                if math.isfinite(exp.sqnr_db):
                    total_err_power += sig_e * (10.0 ** (-exp.sqnr_db / 10.0))

        mp_e = (
            np.frombuffer(pack_e.main_plane, dtype="<u4")
            .astype(np.uint32, copy=True)
            .reshape(n_rows, num_kb, words_per_block)
            if (n_rows > 0 and k_cols > 0)
            else np.empty((n_rows, 0, words_per_block), dtype=np.uint32)
        )
        flat_e, modes_e = offsets_to_flat_numpy(pack_e.block_offsets)
        assert modes_e is not None
        logical_len_e = int(flat_e[-1])
        mp_list.append(mp_e)
        if logical_len_e > 0:
            ev_parts.append(
                np.frombuffer(pack_e.escape_values, dtype=np.uint8)[:logical_len_e].copy()
            )
        blk_len_parts.append(np.diff(flat_e))
        blk_mode_parts.append(modes_e)
        rs_list.append(rs_np.astype(np.float32, copy=False))
        is_list.append(is_np)
        total_escapes += pack_e.num_escapes

    main_plane = np.ascontiguousarray(np.stack(mp_list, axis=0), dtype=np.uint32)
    raw_ev = np.concatenate(ev_parts, axis=0) if ev_parts else np.empty((0,), dtype=np.uint8)
    escape_values = np.frombuffer(pad_varstream_bytes(raw_ev.tobytes()), dtype=np.uint8).copy()
    all_blk_lens = (
        np.concatenate(blk_len_parts, axis=0) if blk_len_parts else np.empty((0,), dtype=np.int64)
    )
    all_blk_modes = (
        np.concatenate(blk_mode_parts, axis=0) if blk_mode_parts else np.empty((0,), dtype=np.uint8)
    )
    _, offset_page_bases, offset_local_u16 = build_hierarchical_offsets_numpy(
        all_blk_lens,
        page_blocks=ESCAPE_V2_PAGE_BLOCKS,
        blk_modes=all_blk_modes,
    )
    row_scale = np.ascontiguousarray(np.stack(rs_list, axis=0), dtype=np.float32)

    input_scale: np.ndarray | None = None
    if any(sc is not None for sc in is_list):
        ones_is = np.ones((k_cols,), dtype=np.float32)
        input_scale = np.ascontiguousarray(
            np.stack([sc if sc is not None else ones_is for sc in is_list], axis=0),
            dtype=np.float32,
        )

    out_tuple = (
        main_plane,
        escape_values,
        offset_page_bases,
        offset_local_u16,
        row_scale,
        input_scale,
        total_escapes,
    )
    if return_stats:
        mode_counts = (
            int(np.sum(all_blk_modes == 0)),
            int(np.sum(all_blk_modes == 1)),
            int(np.sum(all_blk_modes == 2)),
        )
        sqnr_db = (
            _sqnr_db_from_powers(total_sig_power, total_err_power)
            if (n_rows > 0 and k_cols > 0)
            else None
        )
        return (*out_tuple, {"sqnr_db": sqnr_db, "mode_counts": mode_counts})
    return out_tuple


def _pack_shared_2d_v2(
    weight_2d: Any,
    *,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    resolved_device: str,
    rd_waterfill: bool = True,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    sinq_tol: float = 0.0,
    target_bpw: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    w_np = (
        weight_2d.detach().float().cpu().numpy()
        if _is_torch_tensor(weight_2d)
        else np.asarray(weight_2d, dtype=np.float32)
    )
    exp = export_packed_layer(
        "shared.weight",
        w_np,
        logical_bits=7,
        escape_target=escape_target,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        k_group=k_group,
        sinq_absorbed=False,
        device=resolved_device,
        escape_value_bits=6,
        rd_waterfill=rd_waterfill,
        format_version=FORMAT_VERSION_V2,
        outlier_guard_ratio=outlier_guard_ratio,
        target_bpw=target_bpw,
        sinq_tol=sinq_tol,
    )
    p = exp.prefix
    is_key = f"{p}.{TENSOR_SUFFIX_INPUT_SCALE}"
    isc = None
    if is_key in exp.tensors and not bool(
        np.allclose(exp.tensors[is_key], 1.0, rtol=1e-5, atol=1e-6)
    ):
        isc = exp.tensors[is_key]
    return (
        exp.tensors[f"{p}.{TENSOR_SUFFIX_MAIN_PLANE}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_ESCAPE_VALUES}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"],
        exp.tensors[f"{p}.{TENSOR_SUFFIX_ROW_SCALE}"],
        isc,
    )


@dataclass(frozen=True)
class PackedMoELayerExport:
    """Packed Reverse MoE layer artifact ready for `.safetensors` export and vLLM loading."""

    prefix: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    backbone_expert_ids: tuple[int, ...]
    super_expert_ids: tuple[int, ...]
    shared_mode: str
    k_group: int
    logical_bits: int
    escape_target: float
    use_sinq: bool
    pack_device: str
    tensors: dict[str, np.ndarray]
    bf16_keys: frozenset[str]
    w13_num_escapes: int
    w2_num_escapes: int
    w13_escape_rate: float
    w2_escape_rate: float
    original_bf16_bytes: int
    physical_packed_bytes: int
    format_version: str = FORMAT_VERSION
    w13_sqnr_db: float | None = None
    w2_sqnr_db: float | None = None
    w13_target_bpw: float | None = None
    w2_target_bpw: float | None = None
    w13_effective_bpw: float | None = None
    w2_effective_bpw: float | None = None
    backbone_effective_bpw: float | None = None
    effective_bpw: float | None = None
    w13_mode_counts: tuple[int, int, int] = (0, 0, 0)
    w2_mode_counts: tuple[int, int, int] = (0, 0, 0)

    @property
    def compression_ratio_vs_bf16(self) -> float:
        if self.physical_packed_bytes <= 0:
            return 0.0
        return float(self.original_bf16_bytes) / float(self.physical_packed_bytes)


def export_packed_moe_layer(
    prefix: str,
    w13: Any,
    w2: Any,
    *,
    shared_w13: Any | None = None,
    shared_w2: Any | None = None,
    super_expert_policy: SuperExpertPolicy | None = None,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    device: str = "auto",
    escape_value_bits: int | None = None,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    sinq_tol: float | None = None,
    target_bpw: float | None = None,
) -> PackedMoELayerExport:
    """Pack one Reverse MoE layer (`w13`, `w2`, optional `shared_*`) into contiguous arrays."""
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    eff_ev_bits = (
        (6 if format_version == FORMAT_VERSION_V2 else 8)
        if escape_value_bits is None
        else int(escape_value_bits)
    )
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if eff_ev_bits not in (6, 8):
        raise ValueError(f"escape_value_bits must be 6 or 8, got {eff_ev_bits}")
    if format_version == FORMAT_VERSION_V2 and not (logical_bits == 7 and eff_ev_bits == 6):
        raise ValueError(
            f"format_version {FORMAT_VERSION_V2!r} requires logical_bits=7 and "
            f"escape_value_bits=6, got logical_bits={logical_bits}, "
            f"escape_value_bits={eff_ev_bits}"
        )
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if target_bpw is not None:
        if not math.isfinite(float(target_bpw)) or float(target_bpw) <= 0.0:
            raise ValueError(f"target_bpw must be positive and finite, got {target_bpw}")
        if format_version != FORMAT_VERSION_V2:
            raise ValueError(
                f"target_bpw requires format_version={FORMAT_VERSION_V2!r}, got {format_version!r}"
            )
    if (shared_w13 is None) != (shared_w2 is None):
        raise ValueError("shared_w13 and shared_w2 must both be provided or both None")
    eff_sinq_tol = (
        (DEFAULT_GOLD_V2_SINQ_TOL if format_version == FORMAT_VERSION_V2 else 0.0)
        if sinq_tol is None
        else float(sinq_tol)
    )

    e1, n_w13, h1 = _tensor_shape_3d(w13, "w13")
    e2, h2, inter = _tensor_shape_3d(w2, "w2")
    if e1 != e2 or e1 <= 0:
        raise ValueError(f"w13/w2 expert count mismatch or empty: {e1} vs {e2}")
    if h1 != h2 or n_w13 != 2 * inter:
        raise ValueError(
            f"Incompatible MoE shapes: w13={(e1, n_w13, h1)} vs w2={(e2, h2, inter)} "
            f"(expected w13=[E, 2*I, H] and w2=[E, H, I])"
        )

    num_experts = e1
    hidden_size = h1
    policy = super_expert_policy if super_expert_policy is not None else SuperExpertPolicy()
    super_ids, backbone_ids = resolve_super_expert_ids(prefix, num_experts, policy)
    resolved_device = resolve_pack_device(device)
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)
    else:
        torch_dev_for_mem = None

    if target_bpw is not None:
        w13_t_bpw: float | None
        w2_t_bpw: float | None
        w13_t_bpw, w2_t_bpw = solve_moe_pair_target_bpw(
            hidden_size, inter, float(target_bpw), k_group=k_group
        )
        pair_bpw: dict[str, float | None] = {"w13": w13_t_bpw, "w2": w2_t_bpw}
    else:
        w13_t_bpw, w2_t_bpw = None, None
        pair_bpw = {"w13": None, "w2": None}

    key_pref = f"{prefix}." if prefix else ""
    tensors: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()
    esc_counts: dict[str, int] = {}
    sqnr_by_tag: dict[str, float | None] = {"w13": None, "w2": None}
    mode_counts_by_tag: dict[str, tuple[int, int, int]] = {"w13": (0, 0, 0), "w2": (0, 0, 0)}
    packed_bytes_by_tag: dict[str, int] = {"w13": 0, "w2": 0}

    for tag, raw_3d, n_rows, k_cols in (
        ("w13", w13, 2 * inter, hidden_size),
        ("w2", w2, hidden_size, inter),
    ):
        tag_keys: list[str] = []
        if format_version == FORMAT_VERSION_V2:
            if resolved_device != "cpu":
                mp, ev, pb, loc, rs, isc, n_esc, v2_stats = _pack_backbone_3d_v2_gpu(
                    raw_3d,
                    backbone_ids,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    sinq_tol=eff_sinq_tol,
                    k_group=k_group,
                    resolved_device=resolved_device,
                    rd_waterfill=rd_waterfill,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=pair_bpw[tag],
                    return_stats=True,
                )
            else:
                mp, ev, pb, loc, rs, isc, n_esc, v2_stats = _pack_backbone_3d_v2_cpu(
                    raw_3d,
                    backbone_ids,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    sinq_tol=eff_sinq_tol,
                    k_group=k_group,
                    rd_waterfill=rd_waterfill,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=pair_bpw[tag],
                    return_stats=True,
                )
            sqnr_by_tag[tag] = v2_stats["sqnr_db"]
            mode_counts_by_tag[tag] = v2_stats["mode_counts"]
            k_mp = f"{key_pref}{tag}_{TENSOR_SUFFIX_MAIN_PLANE}"
            k_ev = f"{key_pref}{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}"
            k_pb = f"{key_pref}{tag}_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"
            k_loc = f"{key_pref}{tag}_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"
            k_rs = f"{key_pref}{tag}_{TENSOR_SUFFIX_ROW_SCALE}"
            tensors[k_mp] = mp
            tensors[k_ev] = ev
            tensors[k_pb] = pb
            tensors[k_loc] = loc
            tensors[k_rs] = rs
            tag_keys.extend((k_mp, k_ev, k_pb, k_loc, k_rs))
        else:
            if resolved_device != "cpu":
                mp, ev, bo, rs, isc, n_esc = _pack_backbone_3d_gpu(
                    raw_3d,
                    backbone_ids,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    resolved_device=resolved_device,
                    escape_value_bits=eff_ev_bits,
                    rd_waterfill=rd_waterfill,
                )
            else:
                mp, ev, bo, rs, isc, n_esc = _pack_backbone_3d_cpu(
                    raw_3d,
                    backbone_ids,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=use_sinq,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    escape_value_bits=eff_ev_bits,
                    rd_waterfill=rd_waterfill,
                )

            k_mp = f"{key_pref}{tag}_{TENSOR_SUFFIX_MAIN_PLANE}"
            k_ev = f"{key_pref}{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}"
            k_bo = f"{key_pref}{tag}_{TENSOR_SUFFIX_BLOCK_OFFSETS}"
            k_rs = f"{key_pref}{tag}_{TENSOR_SUFFIX_ROW_SCALE}"
            tensors[k_mp] = mp
            tensors[k_ev] = ev
            tensors[k_bo] = bo
            tensors[k_rs] = rs
            tag_keys.extend((k_mp, k_ev, k_bo, k_rs))
        if isc is not None:
            is_key = f"{key_pref}{tag}_{TENSOR_SUFFIX_INPUT_SCALE}"
            tensors[is_key] = isc
            bf16_keys.add(is_key)
            tag_keys.append(is_key)
        packed_bytes_by_tag[tag] = sum(
            int(tensors[k].size) * 2 if k in bf16_keys else int(tensors[k].nbytes) for k in tag_keys
        )
        esc_counts[tag] = n_esc

    if super_ids:
        sw13 = np.stack([_extract_bf16_as_f32_numpy(w13[eid]) for eid in super_ids], axis=0)
        sw2 = np.stack([_extract_bf16_as_f32_numpy(w2[eid]) for eid in super_ids], axis=0)
        sw13_key = f"{key_pref}super_w13"
        sw2_key = f"{key_pref}super_w2"
        tensors[sw13_key] = np.ascontiguousarray(sw13, dtype=np.float32)
        tensors[sw2_key] = np.ascontiguousarray(sw2, dtype=np.float32)
        bf16_keys.update({sw13_key, sw2_key})

    orig_shared_elems = 0
    shared_mode = "none"
    if shared_w13 is not None and shared_w2 is not None:
        sh_n13, sh_h1 = _tensor_shape_2d(shared_w13, "shared_w13")
        sh_h2, sh_inter = _tensor_shape_2d(shared_w2, "shared_w2")
        if sh_h1 != hidden_size or sh_h2 != hidden_size or sh_n13 != 2 * sh_inter:
            raise ValueError(
                f"Incompatible shared expert shapes: shared_w13={(sh_n13, sh_h1)}, "
                f"shared_w2={(sh_h2, sh_inter)} for hidden_size={hidden_size}"
            )
        orig_shared_elems = sh_n13 * sh_h1 + sh_h2 * sh_inter
        if policy.quantize_shared_experts:
            if format_version == FORMAT_VERSION_V2:
                shared_mode = "escape_int7_v2"
                if target_bpw is not None:
                    sh_w13_bpw, sh_w2_bpw = solve_moe_pair_target_bpw(
                        hidden_size, sh_inter, float(target_bpw), k_group=k_group
                    )
                    sh_pair_bpw: dict[str, float | None] = {
                        "w13": sh_w13_bpw,
                        "w2": sh_w2_bpw,
                    }
                else:
                    sh_pair_bpw = {"w13": None, "w2": None}
                for tag, raw_sh in (("w13", shared_w13), ("w2", shared_w2)):
                    mp_s, ev_s, pb_s, loc_s, rs_s, is_s = _pack_shared_2d_v2(
                        raw_sh,
                        escape_target=escape_target,
                        use_sinq=use_sinq,
                        sinq_iters=sinq_iters,
                        k_group=k_group,
                        resolved_device=resolved_device,
                        rd_waterfill=rd_waterfill,
                        outlier_guard_ratio=outlier_guard_ratio,
                        sinq_tol=eff_sinq_tol,
                        target_bpw=sh_pair_bpw[tag],
                    )
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_MAIN_PLANE}"] = mp_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}"] = ev_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"] = pb_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"] = loc_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_ROW_SCALE}"] = rs_s
                    if is_s is not None:
                        sh_is_key = f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_INPUT_SCALE}"
                        tensors[sh_is_key] = is_s
                        bf16_keys.add(sh_is_key)
            else:
                shared_mode = "escape_int7"
                for tag, raw_sh in (("w13", shared_w13), ("w2", shared_w2)):
                    mp_s, ev_s, bo_s, rs_s, is_s = _pack_shared_2d(
                        raw_sh,
                        logical_bits=7,
                        escape_target=escape_target,
                        use_sinq=use_sinq,
                        sinq_iters=sinq_iters,
                        k_group=k_group,
                        resolved_device=resolved_device,
                        escape_value_bits=eff_ev_bits,
                        rd_waterfill=rd_waterfill,
                    )
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_MAIN_PLANE}"] = mp_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}"] = ev_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_BLOCK_OFFSETS}"] = bo_s
                    tensors[f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_ROW_SCALE}"] = rs_s
                    if is_s is not None:
                        sh_is_key = f"{key_pref}shared_{tag}_{TENSOR_SUFFIX_INPUT_SCALE}"
                        tensors[sh_is_key] = is_s
                        bf16_keys.add(sh_is_key)
        else:
            shared_mode = "bf16"
            sh13_key = f"{key_pref}shared_w13"
            sh2_key = f"{key_pref}shared_w2"
            tensors[sh13_key] = np.ascontiguousarray(
                _extract_bf16_as_f32_numpy(shared_w13), dtype=np.float32
            )
            tensors[sh2_key] = np.ascontiguousarray(
                _extract_bf16_as_f32_numpy(shared_w2), dtype=np.float32
            )
            bf16_keys.update({sh13_key, sh2_key})

    e_b = len(backbone_ids)
    b_w13_elems = e_b * (2 * inter) * hidden_size
    b_w2_elems = e_b * hidden_size * inter
    orig_routed_elems = num_experts * ((2 * inter) * hidden_size + hidden_size * inter)
    orig_total_elems = orig_routed_elems + orig_shared_elems
    orig_bf16_bytes = orig_total_elems * 2

    packed_bytes = 0
    for k, arr in tensors.items():
        if k in bf16_keys:
            packed_bytes += int(arr.size) * 2
        else:
            packed_bytes += int(arr.nbytes)

    w13_eff_bpw = (
        (packed_bytes_by_tag["w13"] * 8.0) / float(b_w13_elems) if b_w13_elems > 0 else 0.0
    )
    w2_eff_bpw = (packed_bytes_by_tag["w2"] * 8.0) / float(b_w2_elems) if b_w2_elems > 0 else 0.0
    b_total_elems = b_w13_elems + b_w2_elems
    backbone_eff_bpw = (
        ((packed_bytes_by_tag["w13"] + packed_bytes_by_tag["w2"]) * 8.0) / float(b_total_elems)
        if b_total_elems > 0
        else 0.0
    )
    layer_eff_bpw = (packed_bytes * 8.0) / float(orig_total_elems) if orig_total_elems > 0 else 0.0

    return PackedMoELayerExport(
        prefix=prefix,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=inter,
        backbone_expert_ids=backbone_ids,
        super_expert_ids=super_ids,
        shared_mode=shared_mode,
        k_group=k_group,
        logical_bits=logical_bits,
        escape_target=float(escape_target),
        use_sinq=use_sinq,
        pack_device=resolved_device,
        tensors=tensors,
        bf16_keys=frozenset(bf16_keys),
        w13_num_escapes=esc_counts["w13"],
        w2_num_escapes=esc_counts["w2"],
        w13_escape_rate=(esc_counts["w13"] / float(b_w13_elems)) if b_w13_elems > 0 else 0.0,
        w2_escape_rate=(esc_counts["w2"] / float(b_w2_elems)) if b_w2_elems > 0 else 0.0,
        original_bf16_bytes=orig_bf16_bytes,
        physical_packed_bytes=packed_bytes,
        format_version=format_version,
        w13_sqnr_db=sqnr_by_tag["w13"],
        w2_sqnr_db=sqnr_by_tag["w2"],
        w13_target_bpw=w13_t_bpw,
        w2_target_bpw=w2_t_bpw,
        w13_effective_bpw=w13_eff_bpw,
        w2_effective_bpw=w2_eff_bpw,
        backbone_effective_bpw=backbone_eff_bpw,
        effective_bpw=layer_eff_bpw,
        w13_mode_counts=mode_counts_by_tag["w13"],
        w2_mode_counts=mode_counts_by_tag["w2"],
    )
