"""Per-layer CPU/GPU packing and tensor export helpers for escape_int6/7 checkpoints."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from bitloom_core.bitpack import (
    VALID_ESCAPE_VALUE_BITS,
    EscapeInt6BlockPack,
)
from bitloom_core.format_v2 import (
    EscapeInt7V2BlockPack,
)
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
)

from bitloom_packer.analyzers.entropy import classify_layer_name, compute_sqnr_db
from bitloom_packer.encoders._ckpt_codec import (
    pack_escape_int6_numpy,
    pack_escape_int7_v2_numpy,
)
from bitloom_packer.encoders._ckpt_config import _strip_weight_suffix
from bitloom_packer.encoders.escape_int6 import quantize_to_escape_grid_numpy
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
    allocate_escape_v2_nonlinear_numpy,
    allocate_escape_v2_nonlinear_torch,
    quantize_escape_rd_waterfill_numpy,
    quantize_escape_rd_waterfill_torch,
)
from bitloom_packer.safetensors_io import round_f32_to_bf16
from bitloom_packer.transforms.sinq import (
    SharedSinqResult,
    SinqResult,
    compute_shared_col_scales,
    sinq_normalize,
)


@dataclass(frozen=True)
class PackedLayerExport:
    """Packed escape_int6/7 layer artifact ready for disk export and zero-copy SM86 GPU loading."""

    tensor_name: str
    prefix: str
    layer_type: str
    rows: int
    cols: int
    k_group: int
    logical_bits: int
    escape_target: float
    actual_escape_rate: float
    num_escapes: int
    effective_bpw_esc8: float
    effective_bpw_esc6: float
    sqnr_db: float
    sinq_used: bool
    sinq_absorbed: bool
    tensors: dict[str, np.ndarray]
    pack: EscapeInt6BlockPack | EscapeInt7V2BlockPack
    format_version: str = FORMAT_VERSION

    @property
    def has_input_scale(self) -> bool:
        return f"{self.prefix}.{TENSOR_SUFFIX_INPUT_SCALE}" in self.tensors

    @property
    def physical_packed_bytes(self) -> int:
        """Physical byte footprint in GPU HBM / safetensors (counting `.input_scale` as BF16 2B)."""
        is_key = f"{self.prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"
        total = 0
        for key, arr in self.tensors.items():
            if key == is_key:
                total += int(arr.size) * 2
            else:
                total += int(arr.nbytes)
        return total


def resolve_pack_device(device: str = "auto") -> str:
    """Resolve packing execution device ('auto' -> streaming 'cuda' if available, else 'cpu')."""
    norm = str(device).strip().lower()
    if norm == "auto":
        if (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("bitloom_kernels") is not None
        ):
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                return "cuda"
        return "cpu"
    if norm in ("cpu", "numpy"):
        return "cpu"
    if norm == "cuda" or norm.startswith("cuda:"):
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError(
                f"CUDA device {device!r} requested for packing, but PyTorch is not installed"
            )
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {device!r} requested for packing, but torch.cuda is not available"
            )
        return norm
    raise ValueError(f"Unsupported pack device {device!r}; expected 'auto', 'cpu', or 'cuda[:idx]'")


def _torch_u32_to_numpy(tensor: Any) -> np.ndarray:
    """Copy a PyTorch uint32 tensor to a contiguous native NumPy uint32 array."""
    import torch  # noqa: PLC0415

    return np.ascontiguousarray(
        tensor.detach().to(device="cpu").contiguous().view(torch.int32).numpy().view(np.uint32)
    )


def _sinq_normalize_on_device(
    weight: np.ndarray,
    *,
    num_iters: int = 8,
    resolved_device: str = "cpu",
    tol: float = 0.0,
) -> SinqResult:
    if resolved_device == "cpu":
        return sinq_normalize(weight, num_iters=num_iters, tol=tol)

    import torch  # noqa: PLC0415
    from bitloom_kernels.quantize import sinq_normalize_torch  # noqa: PLC0415

    w = np.asarray(weight, dtype=np.float32)
    torch_dev = torch.device(resolved_device)
    with torch.no_grad():
        w_gpu = torch.as_tensor(w, dtype=torch.float32, device=torch_dev)
        norm_gpu, rs_gpu, cs_gpu = sinq_normalize_torch(w_gpu, num_iters=num_iters, tol=tol)
        norm_np = norm_gpu.cpu().numpy().astype(np.float32, copy=True)
        rs_np = rs_gpu.cpu().numpy().astype(np.float32, copy=True)
        cs_np = cs_gpu.cpu().numpy().astype(np.float32, copy=True)
        del w_gpu, norm_gpu, rs_gpu, cs_gpu
    return SinqResult(
        normalized=norm_np,
        row_scales=rs_np,
        col_scales=cs_np,
        imbalance_before=0.0,
        imbalance_after=0.0,
        iterations=num_iters,
    )


def _compute_shared_col_scales_on_device(
    weights: Sequence[np.ndarray],
    *,
    num_iters: int = 8,
    resolved_device: str = "cpu",
    tol: float = 0.0,
) -> SharedSinqResult:
    if resolved_device == "cpu":
        return compute_shared_col_scales(weights, num_iters=num_iters, tol=tol)

    if not weights:
        raise ValueError("weights must contain at least one 2D matrix")

    import torch  # noqa: PLC0415
    from bitloom_kernels.quantize import sinq_normalize_torch  # noqa: PLC0415

    mats = [np.asarray(w, dtype=np.float32) for w in weights]
    torch_dev = torch.device(resolved_device)
    with torch.no_grad():
        stacked_gpu = torch.cat(
            [torch.as_tensor(m, dtype=torch.float32, device=torch_dev) for m in mats],
            dim=0,
        )
        norm_gpu, rs_gpu, cs_gpu = sinq_normalize_torch(stacked_gpu, num_iters=num_iters, tol=tol)
        cs_np = cs_gpu.cpu().numpy().astype(np.float32, copy=True)
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        offset = 0
        for mat in mats:
            rows = int(mat.shape[0])
            norm_i = norm_gpu[offset : offset + rows].cpu().numpy().astype(np.float32, copy=True)
            rs_i = rs_gpu[offset : offset + rows].cpu().numpy().astype(np.float32, copy=True)
            layers.append((norm_i, rs_i))
            offset += rows
        del stacked_gpu, norm_gpu, rs_gpu, cs_gpu
    return SharedSinqResult(col_scales=cs_np, layers=tuple(layers))


def _build_v2_escape_tensors(
    prefix: str,
    pack_v2: EscapeInt7V2BlockPack,
    fused_row_scale: np.ndarray,
    input_scale_bf16: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], float]:
    rows, cols = pack_v2.rows, pack_v2.cols
    words_per_block = pack_v2.words_per_block
    num_k_blocks = pack_v2.num_k_blocks
    if rows == 0 or cols == 0:
        main_u32 = np.empty((rows, 0, words_per_block), dtype=np.uint32)
    else:
        main_u32 = (
            np.frombuffer(pack_v2.main_plane, dtype="<u4")
            .astype(np.uint32, copy=True)
            .reshape(rows, num_k_blocks, words_per_block)
        )
    tensors: dict[str, np.ndarray] = {
        f"{prefix}.{TENSOR_SUFFIX_MAIN_PLANE}": main_u32,
        f"{prefix}.{TENSOR_SUFFIX_ESCAPE_VALUES}": np.frombuffer(
            pack_v2.escape_values, dtype=np.uint8
        ).copy(),
        f"{prefix}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}": np.asarray(
            pack_v2.block_offsets.page_bases, dtype=np.uint32
        ),
        f"{prefix}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}": np.asarray(
            pack_v2.block_offsets.local_offsets, dtype=np.uint16
        ),
        f"{prefix}.{TENSOR_SUFFIX_ROW_SCALE}": fused_row_scale,
    }
    extra_bpw = 0.0
    if input_scale_bf16 is not None:
        tensors[f"{prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"] = input_scale_bf16
        if rows * cols > 0:
            extra_bpw = (cols * 16.0) / float(rows * cols)
    return tensors, extra_bpw


def _export_packed_layer_gpu(
    name: str,
    w: np.ndarray,
    *,
    logical_bits: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    sinq_result: SinqResult | None,
    sinq_absorbed: bool,
    resolved_device: str,
    escape_value_bits: int = 8,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    sinq_tol: float = 0.0,
) -> PackedLayerExport:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.quantize import (  # noqa: PLC0415
        _quantize_to_escape_grid_torch,
        compute_escape_step_sizes_torch,
        compute_sqnr_db_torch,
        sinq_normalize_torch,
    )

    rows, cols = int(w.shape[0]), int(w.shape[1])
    q_max = (
        120 if (logical_bits == 7 and escape_value_bits == 6) else ((1 << (logical_bits - 1)) - 1)
    )
    torch_dev = torch.device(resolved_device)

    with torch.no_grad():
        w_gpu = torch.as_tensor(w, dtype=torch.float32, device=torch_dev)
        if use_sinq:
            if sinq_result is not None:
                work_gpu = torch.as_tensor(
                    sinq_result.normalized, dtype=torch.float32, device=torch_dev
                )
                row_scales_gpu = torch.as_tensor(
                    sinq_result.row_scales, dtype=torch.float32, device=torch_dev
                )
                col_scales_gpu = torch.as_tensor(
                    sinq_result.col_scales, dtype=torch.float32, device=torch_dev
                )
            else:
                work_gpu, row_scales_gpu, col_scales_gpu = sinq_normalize_torch(
                    w_gpu, num_iters=sinq_iters, tol=sinq_tol
                )
            eff_absorbed = bool(sinq_absorbed)
        else:
            work_gpu = w_gpu
            row_scales_gpu = torch.ones((rows,), dtype=torch.float32, device=torch_dev)
            col_scales_gpu = torch.ones((cols,), dtype=torch.float32, device=torch_dev)
            eff_absorbed = False

        if use_sinq and not eff_absorbed:
            col_bf16_gpu = col_scales_gpu.to(torch.bfloat16).to(torch.float32)
            eff_col_gpu = col_bf16_gpu
        else:
            col_bf16_gpu = None
            eff_col_gpu = col_scales_gpu

        if format_version == FORMAT_VERSION_V2:
            if rd_waterfill:
                q_gpu, fused_row_scale_gpu = allocate_escape_v2_nonlinear_torch(
                    w_gpu,
                    eff_col_gpu,
                    k_group=k_group,
                    escape_target=escape_target,
                    target_bpw=target_bpw,
                    outlier_guard_ratio=outlier_guard_ratio,
                )
            else:
                step_sizes_gpu = compute_escape_step_sizes_torch(
                    work_gpu.abs(), q_max, escape_target
                )
                q_gpu_f, _ = _quantize_to_escape_grid_torch(
                    work_gpu / step_sizes_gpu.unsqueeze(1),
                    logical_bits=logical_bits,
                    escape_value_bits=escape_value_bits,
                )
                q_gpu = q_gpu_f.to(torch.int8)
                fused_row_scale_gpu = (row_scales_gpu * step_sizes_gpu).to(torch.float32)

            recon_gpu = (
                q_gpu.to(torch.float32) * fused_row_scale_gpu.unsqueeze(1)
            ) * eff_col_gpu.unsqueeze(0)
            sqnr = compute_sqnr_db_torch(w_gpu, recon_gpu)
            q_np = q_gpu.detach().cpu().numpy()
            fused_row_scale = (
                fused_row_scale_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
            )
            input_scale_bf16 = (
                col_bf16_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
                if col_bf16_gpu is not None
                else None
            )
            del w_gpu, work_gpu, q_gpu, recon_gpu

            pack_v2 = pack_escape_int7_v2_numpy(q_np, k_group=k_group)
            prefix = _strip_weight_suffix(name)
            tensors_v2, extra_bpw = _build_v2_escape_tensors(
                prefix, pack_v2, fused_row_scale, input_scale_bf16
            )
            bpw_v2 = pack_v2.effective_bpw() + extra_bpw
            return PackedLayerExport(
                tensor_name=name,
                prefix=prefix,
                layer_type=classify_layer_name(name),
                rows=rows,
                cols=cols,
                k_group=k_group,
                logical_bits=logical_bits,
                escape_target=float(escape_target),
                actual_escape_rate=pack_v2.escape_rate,
                num_escapes=pack_v2.num_escapes,
                effective_bpw_esc8=bpw_v2,
                effective_bpw_esc6=bpw_v2,
                sqnr_db=sqnr,
                sinq_used=use_sinq,
                sinq_absorbed=eff_absorbed,
                tensors=tensors_v2,
                pack=pack_v2,
                format_version=FORMAT_VERSION_V2,
            )

        if rd_waterfill:
            q_gpu, fused_row_scale_gpu = quantize_escape_rd_waterfill_torch(
                w_gpu,
                eff_col_gpu,
                logical_bits=logical_bits,
                escape_target=escape_target,
                escape_value_bits=escape_value_bits,
            )
        else:
            step_sizes_gpu = compute_escape_step_sizes_torch(work_gpu.abs(), q_max, escape_target)
            q_gpu_f, _ = _quantize_to_escape_grid_torch(
                work_gpu / step_sizes_gpu.unsqueeze(1),
                logical_bits=logical_bits,
                escape_value_bits=escape_value_bits,
            )
            q_gpu = q_gpu_f.to(torch.int8)
            fused_row_scale_gpu = (row_scales_gpu * step_sizes_gpu).to(torch.float32)
        packed_gpu = pack_escape_int6_for_gpu(
            q_gpu,
            fused_row_scale_gpu,
            logical_bits=logical_bits,
            k_group=k_group,
            escape_value_bits=escape_value_bits,
        )

        recon_gpu = (
            q_gpu.to(torch.float32) * fused_row_scale_gpu.unsqueeze(1)
        ) * eff_col_gpu.unsqueeze(0)
        sqnr = compute_sqnr_db_torch(w_gpu, recon_gpu)

        main_u32 = _torch_u32_to_numpy(packed_gpu.main_plane)
        esc_dtype = np.uint8 if escape_value_bits == 6 else np.int8
        esc_arr = packed_gpu.escape_values.detach().cpu().numpy().astype(esc_dtype, copy=True)
        bo_u32 = _torch_u32_to_numpy(packed_gpu.block_escape_offsets)
        fused_row_scale = fused_row_scale_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
        input_scale_bf16 = (
            col_bf16_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
            if col_bf16_gpu is not None
            else None
        )
        del w_gpu, work_gpu, q_gpu, recon_gpu, packed_gpu

    pack = EscapeInt6BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        logical_bits=logical_bits,
        main_plane=np.ascontiguousarray(main_u32, dtype="<u4").tobytes(),
        escape_values=esc_arr.tobytes(),
        block_escape_offsets=tuple(int(x) for x in bo_u32.tolist()),
        escape_value_bits=escape_value_bits,
    )
    prefix = _strip_weight_suffix(name)
    tensors: dict[str, np.ndarray] = {
        f"{prefix}.{TENSOR_SUFFIX_MAIN_PLANE}": main_u32,
        f"{prefix}.{TENSOR_SUFFIX_ESCAPE_VALUES}": esc_arr,
        f"{prefix}.{TENSOR_SUFFIX_BLOCK_OFFSETS}": bo_u32,
        f"{prefix}.{TENSOR_SUFFIX_ROW_SCALE}": fused_row_scale,
    }
    extra_bpw = 0.0
    if input_scale_bf16 is not None:
        tensors[f"{prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"] = input_scale_bf16
        if rows * cols > 0:
            extra_bpw = (cols * 16.0) / float(rows * cols)

    return PackedLayerExport(
        tensor_name=name,
        prefix=prefix,
        layer_type=classify_layer_name(name),
        rows=rows,
        cols=cols,
        k_group=k_group,
        logical_bits=logical_bits,
        escape_target=float(escape_target),
        actual_escape_rate=pack.escape_rate,
        num_escapes=pack.num_escapes,
        effective_bpw_esc8=pack.effective_bpw(escape_value_bits=8) + extra_bpw,
        effective_bpw_esc6=pack.effective_bpw(escape_value_bits=6) + extra_bpw,
        sqnr_db=sqnr,
        sinq_used=use_sinq,
        sinq_absorbed=eff_absorbed,
        tensors=tensors,
        pack=pack,
        format_version=FORMAT_VERSION,
    )


def export_packed_layer(
    name: str,
    weight: np.ndarray,
    *,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    sinq_result: SinqResult | None = None,
    sinq_absorbed: bool = False,
    device: str = "auto",
    escape_value_bits: int | None = None,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    sinq_tol: float = 0.0,
) -> PackedLayerExport:
    """Quantize and bit-pack a single 2D linear weight into GPU-ready zero-copy arrays.

    Exported tensor keys (with ``prefix = name`` minus trailing ``.weight``):
    - Format v1 (``format_version="0.1"``, default):
      ``main_plane``, ``escape_values``, ``block_escape_offsets``, ``row_scale``, optional
      ``input_scale``.
    - Format v2 (``format_version="0.2"``):
      ``main_plane``, ``escape_values`` (4/5/6-bit adaptive + ``pad4``), ``offset_page_bases``
      (64 blocks/page ``uint32``), ``offset_local_u16`` (fused ``(mode << 14) | local``),
      ``row_scale``, optional ``input_scale`` (no ``block_escape_offsets`` / ``block_tail_modes``).
    """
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

    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"export_packed_layer expects a 2D matrix, got shape {w.shape}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if eff_ev_bits not in VALID_ESCAPE_VALUE_BITS:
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

    resolved_device = resolve_pack_device(device)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if resolved_device != "cpu" and rows > 0 and cols > 0:
        return _export_packed_layer_gpu(
            name,
            w,
            logical_bits=logical_bits,
            escape_target=escape_target,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            k_group=k_group,
            sinq_result=sinq_result,
            sinq_absorbed=sinq_absorbed,
            resolved_device=resolved_device,
            escape_value_bits=eff_ev_bits,
            rd_waterfill=rd_waterfill,
            format_version=format_version,
            outlier_guard_ratio=outlier_guard_ratio,
            target_bpw=target_bpw,
            sinq_tol=sinq_tol,
        )

    q_max = 120 if (logical_bits == 7 and eff_ev_bits == 6) else ((1 << (logical_bits - 1)) - 1)
    if use_sinq:
        sinq = (
            sinq_result
            if sinq_result is not None
            else sinq_normalize(w, num_iters=sinq_iters, tol=sinq_tol)
        )
        work = sinq.normalized
        row_scales = sinq.row_scales
        col_scales = sinq.col_scales
        eff_absorbed = bool(sinq_absorbed)
    else:
        work = w
        row_scales = np.ones(rows, dtype=np.float32)
        col_scales = np.ones(cols, dtype=np.float32)
        eff_absorbed = False

    if use_sinq and not eff_absorbed:
        input_scale_bf16: np.ndarray | None = round_f32_to_bf16(col_scales)
        eff_col_scale = input_scale_bf16
    else:
        input_scale_bf16 = None
        eff_col_scale = col_scales.astype(np.float32, copy=False)

    if format_version == FORMAT_VERSION_V2:
        if rd_waterfill:
            q, fused_row_scale = allocate_escape_v2_nonlinear_numpy(
                w,
                eff_col_scale,
                k_group=k_group,
                escape_target=escape_target,
                target_bpw=target_bpw,
                outlier_guard_ratio=outlier_guard_ratio,
            )
        else:
            abs_w = np.abs(work)
            row_max = np.max(abs_w, axis=1) if cols > 0 else np.zeros((rows,), dtype=np.float32)
            min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)
            if escape_target > 0.0 and cols > 0:
                quantile_val = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
                target_step = np.where(quantile_val > 0, quantile_val / 7.5, min_step).astype(
                    np.float32
                )
                step_sizes = np.maximum(target_step, min_step)
            else:
                step_sizes = np.maximum(row_max / 7.0, 1e-8).astype(np.float32)
            q = quantize_to_escape_grid_numpy(
                work / step_sizes[:, None] if cols > 0 else work,
                logical_bits=logical_bits,
                escape_value_bits=eff_ev_bits,
            )
            fused_row_scale = (row_scales * step_sizes).astype(np.float32)

        pack_v2 = pack_escape_int7_v2_numpy(q, k_group=k_group)
        prefix = _strip_weight_suffix(name)
        tensors_v2, extra_bpw = _build_v2_escape_tensors(
            prefix, pack_v2, fused_row_scale, input_scale_bf16
        )
        recon = (q.astype(np.float32) * fused_row_scale[:, None]) * eff_col_scale[None, :]
        sqnr = compute_sqnr_db(w, recon)
        bpw_v2 = pack_v2.effective_bpw() + extra_bpw
        return PackedLayerExport(
            tensor_name=name,
            prefix=prefix,
            layer_type=classify_layer_name(name),
            rows=rows,
            cols=cols,
            k_group=k_group,
            logical_bits=logical_bits,
            escape_target=float(escape_target),
            actual_escape_rate=pack_v2.escape_rate,
            num_escapes=pack_v2.num_escapes,
            effective_bpw_esc8=bpw_v2,
            effective_bpw_esc6=bpw_v2,
            sqnr_db=sqnr,
            sinq_used=use_sinq,
            sinq_absorbed=eff_absorbed,
            tensors=tensors_v2,
            pack=pack_v2,
            format_version=FORMAT_VERSION_V2,
        )

    if rd_waterfill:
        q, fused_row_scale = quantize_escape_rd_waterfill_numpy(
            w,
            eff_col_scale,
            logical_bits=logical_bits,
            escape_target=escape_target,
            escape_value_bits=eff_ev_bits,
        )
    else:
        abs_w = np.abs(work)
        row_max = np.max(abs_w, axis=1)
        min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)

        if escape_target > 0.0:
            quantile_val = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
            target_step = np.where(quantile_val > 0, quantile_val / 7.5, min_step).astype(
                np.float32
            )
            step_sizes = np.maximum(target_step, min_step)
        else:
            step_sizes = np.maximum(row_max / 7.0, 1e-8).astype(np.float32)

        q = quantize_to_escape_grid_numpy(
            work / step_sizes[:, None],
            logical_bits=logical_bits,
            escape_value_bits=eff_ev_bits,
        )
        fused_row_scale = (row_scales * step_sizes).astype(np.float32)

    pack = pack_escape_int6_numpy(
        q,
        k_group=k_group,
        logical_bits=logical_bits,
        escape_value_bits=eff_ev_bits,
    )

    words_per_block = pack.words_per_block
    num_k_blocks = pack.num_k_blocks
    if rows == 0 or cols == 0:
        main_u32 = np.empty((rows, 0, words_per_block), dtype=np.uint32)
    else:
        main_u32 = (
            np.frombuffer(pack.main_plane, dtype="<u4")
            .astype(np.uint32, copy=True)
            .reshape(rows, num_k_blocks, words_per_block)
        )

    prefix = _strip_weight_suffix(name)
    esc_dtype = np.uint8 if eff_ev_bits == 6 else np.int8
    tensors: dict[str, np.ndarray] = {
        f"{prefix}.{TENSOR_SUFFIX_MAIN_PLANE}": main_u32,
        f"{prefix}.{TENSOR_SUFFIX_ESCAPE_VALUES}": np.frombuffer(
            pack.escape_values, dtype=esc_dtype
        ).copy(),
        f"{prefix}.{TENSOR_SUFFIX_BLOCK_OFFSETS}": np.asarray(
            pack.block_escape_offsets, dtype=np.uint32
        ),
        f"{prefix}.{TENSOR_SUFFIX_ROW_SCALE}": fused_row_scale,
    }

    extra_bpw = 0.0
    if input_scale_bf16 is not None:
        tensors[f"{prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"] = input_scale_bf16
        if rows * cols > 0:
            extra_bpw = (cols * 16.0) / float(rows * cols)

    recon = (q.astype(np.float32) * fused_row_scale[:, None]) * eff_col_scale[None, :]
    sqnr = compute_sqnr_db(w, recon)

    return PackedLayerExport(
        tensor_name=name,
        prefix=prefix,
        layer_type=classify_layer_name(name),
        rows=rows,
        cols=cols,
        k_group=k_group,
        logical_bits=logical_bits,
        escape_target=float(escape_target),
        actual_escape_rate=pack.escape_rate,
        num_escapes=pack.num_escapes,
        effective_bpw_esc8=pack.effective_bpw(escape_value_bits=8) + extra_bpw,
        effective_bpw_esc6=pack.effective_bpw(escape_value_bits=6) + extra_bpw,
        sqnr_db=sqnr,
        sinq_used=use_sinq,
        sinq_absorbed=eff_absorbed,
        tensors=tensors,
        pack=pack,
        format_version=FORMAT_VERSION,
    )
