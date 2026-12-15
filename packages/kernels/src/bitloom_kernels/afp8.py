"""Independent JIT loader and PyTorch operator wrappers for A-FP8 Prefill (SM89+/SM120).

Provides zero-HBM-writeback fused Prefill paths that decode ``escape_int7 (esc6)`` and
``bitmap_fp8`` directly in registers to 0-ULP ``FP8 E4M3`` operands feeding FP8 Tensor Cores
(``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``), paired with per-token dynamic FP8
activation quantization. Compiles cleanly on SM86 via ``#if __CUDA_ARCH__ >= 890`` guards.

All ``torch`` imports are strictly deferred so the pure-CPU workspace gate runs without PyTorch.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight
from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight, EscapeInt7V2GpuWeight
from bitloom_kernels.jit import (
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    is_kernel_extension_cuda_available,
    load_prebuilt_extension_so,
)

if TYPE_CHECKING:
    import torch

_LOADED_AFP8_SO_PATH: Path | None = None
_AFP8_OPS_READY = False
_AFP8_FAKE_REGISTERED = False


def csrc_afp8_prefill_dir() -> Path:
    """Return the directory containing ``afp8_prefill`` CUDA/C++ extension sources."""
    return csrc_dir_for("afp8_prefill")


def is_afp8_prefill_cuda_available(*, min_sm: int = 89, device: Any = None) -> bool:
    """Return True iff PyTorch + SM>=min_sm CUDA GPU + prebuilt `.so` or sources exist."""
    eff_device = device
    if eff_device is None and importlib.util.find_spec("torch") is not None:
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                eff_device = torch.cuda.current_device()
        except Exception:
            return False
    return is_kernel_extension_cuda_available(
        "afp8_prefill",
        loaded_so_path=_LOADED_AFP8_SO_PATH,
        min_sm=min_sm,
        device=eff_device,
    )


def load_afp8_prefill_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled BitLoom ``afp8_prefill`` CUDA library."""
    global _LOADED_AFP8_SO_PATH
    if _LOADED_AFP8_SO_PATH is not None and not force_rebuild:
        return _LOADED_AFP8_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom afp8_prefill kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom afp8_prefill CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            "afp8_prefill",
            target_arch=arch,
            source_dir=csrc_afp8_prefill_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_AFP8_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        "afp8_prefill",
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_AFP8_SO_PATH = so_path
    return so_path


def _register_fake_afp8_ops() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::escape_int6_esc6_afp8_prefill_gemm")
    def _escape_int6_esc6_afp8_prefill_gemm_fake(
        x: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        logical_bits: int = 7,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            main_plane.ndim == 3,
            lambda: f"main_plane must be 3D [N, kb, words], got {tuple(main_plane.shape)}",
        )
        torch._check(
            escape_values.ndim == 1 and escape_values.dtype == torch.uint8,
            lambda: "escape_values must be 1D uint8 for esc6",
        )
        torch._check(
            logical_bits in (6, 7),
            lambda: f"logical_bits must be 6 or 7, got {logical_bits}",
        )
        n_out = main_plane.shape[0]
        num_kb = main_plane.shape[1]
        torch._check(
            block_escape_offsets.ndim == 1 and block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: "block_escape_offsets must be 1D [N * kb + 1]",
        )
        torch._check(
            row_scale.ndim == 1 and row_scale.shape[0] == n_out,
            lambda: "row_scale must be 1D [N]",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 1 and input_scale.shape[0] == x.shape[1],
                lambda: "input_scale must be 1D [K]",
            )
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::bitmap_fp8_afp8_prefill_gemm")
    def _bitmap_fp8_afp8_prefill_gemm_fake(
        x: torch.Tensor,
        sign_mant: torch.Tensor,
        exp_bitmap: torch.Tensor,
        exp_dict: torch.Tensor,
        escape_exps: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        group_scales: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            sign_mant.ndim == 3 and sign_mant.dtype == torch.uint8,
            lambda: "sign_mant must be 3D uint8 [N, kb, k_group // 2]",
        )
        torch._check(
            exp_bitmap.ndim == 3 and exp_bitmap.dtype == torch.uint32,
            lambda: "exp_bitmap must be 3D uint32 [N, kb, k_group // 16]",
        )
        torch._check(
            exp_dict.ndim in (1, 2) and exp_dict.dtype == torch.uint8,
            lambda: "exp_dict must be 1D [3] or 2D [N, 3] uint8",
        )
        torch._check(
            escape_exps.ndim == 1 and escape_exps.dtype == torch.uint8,
            lambda: "escape_exps must be 1D uint8",
        )
        n_out = sign_mant.shape[0]
        num_kb = sign_mant.shape[1]
        torch._check(
            block_escape_offsets.ndim == 1 and block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: "block_escape_offsets must be 1D [N * kb + 1]",
        )
        torch._check(
            group_scales.ndim == 2
            and group_scales.shape[0] == n_out
            and group_scales.dtype == torch.bfloat16,
            lambda: "group_scales must be 2D [N, num_groups] bfloat16",
        )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int6_esc6_afp8_moe_gemm")
    def _escape_int6_esc6_afp8_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        logical_bits: int = 7,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.ndim == 1 and slot_ids.dtype == torch.int32,
            lambda: "slot_ids must be 1D [P] int32",
        )
        torch._check(
            main_plane.ndim == 4 and main_plane.dtype == torch.uint32,
            lambda: "main_plane must be 4D [E_b, N, kb, 32] uint32",
        )
        torch._check(
            escape_values.ndim == 1 and escape_values.dtype == torch.uint8,
            lambda: "escape_values must be 1D uint8 for esc6",
        )
        torch._check(
            logical_bits == 7,
            lambda: f"escape_int6_esc6_afp8_moe_gemm requires logical_bits=7, got {logical_bits}",
        )
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        num_kb = main_plane.shape[2]
        if e_b > 0:
            torch._check(
                block_escape_offsets.ndim == 1
                and block_escape_offsets.shape[0] == e_b * n_out * num_kb + 1,
                lambda: "block_escape_offsets must be 1D [E_b * N * kb + 1]",
            )
        torch._check(
            row_scale.ndim == 2 and row_scale.shape[0] == e_b and row_scale.shape[1] == n_out,
            lambda: "row_scale must be 2D [E_b, N]",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 2
                and input_scale.shape[0] == e_b
                and input_scale.shape[1] == x.shape[1]
                and input_scale.dtype == torch.bfloat16,
                lambda: "input_scale must be 2D [E_b, K] bfloat16",
            )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1
                and token_indices.shape[0] == slot_ids.shape[0]
                and token_indices.dtype == torch.int32,
                lambda: "token_indices must be 1D [P] int32",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
        return torch.empty((slot_ids.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::afp8_escape_int7_v2_moe_gemm_out")
    def _afp8_escape_int7_v2_moe_gemm_out_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        offset_page_bases: torch.Tensor,
        offset_local_u16: torch.Tensor,
        row_scale: torch.Tensor,
        out: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        skip_invalid_zero: bool = False,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del skip_invalid_zero
        _afp8_escape_int7_v2_moe_gemm_fake(
            x,
            slot_ids,
            main_plane,
            escape_values,
            offset_page_bases,
            offset_local_u16,
            row_scale,
            input_scale,
            token_indices,
            top_k,
        )
        p_len = slot_ids.shape[0]
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        torch._check(
            out.ndim == 2 and out.shape[0] == p_len and out.shape[1] == n_out,
            lambda: f"out shape must match [{p_len}, {n_out}], got {tuple(out.shape)}",
        )
        torch._check(
            out.dtype == torch.bfloat16 and out.device == x.device,
            lambda: "out must be bfloat16 on same device as x",
        )
        prebuilt_items = (
            ("active_experts", active_experts, e_b),
            ("group_offsets", group_offsets, e_b + 1),
            ("sorted_pairs", sorted_pairs, p_len),
            ("sorted_tokens", sorted_tokens, p_len),
            ("meta_counts", meta_counts, 2),
        )
        present = sum(1 for _, t, _ in prebuilt_items if t is not None)
        torch._check(
            present in (0, 5),
            lambda: (
                "prebuilt MoE groups require all 5 tensors "
                "(active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts)"
            ),
        )
        if present == 5:
            for name, t, min_len in prebuilt_items:
                assert t is not None
                torch._check(
                    t.ndim == 1
                    and t.dtype == torch.int32
                    and t.device == x.device
                    and t.shape[0] >= min_len,
                    lambda n=name, m=min_len: (
                        f"{n} must be 1D int32 on same device as x with len >= {m}"
                    ),
                )
        return out

    @torch.library.register_fake("bitloom::afp8_escape_int7_v2_gemm")
    def _afp8_escape_int7_v2_gemm_fake(
        x: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        offset_page_bases: torch.Tensor,
        offset_local_u16: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            main_plane.ndim == 3 and main_plane.dtype == torch.uint32,
            lambda: (
                f"main_plane must be 3D uint32 [N, kb, words], got "
                f"{main_plane.dtype} {tuple(main_plane.shape)}"
            ),
        )
        torch._check(
            escape_values.ndim == 1 and escape_values.dtype == torch.uint8,
            lambda: "escape_values must be 1D uint8",
        )
        torch._check(
            escape_values.numel() >= 4 and (escape_values.numel() % 4) == 0,
            lambda: (
                f"escape_values must be >= 4 bytes and 4-byte aligned, got {escape_values.numel()}"
            ),
        )
        torch._check(
            offset_page_bases.ndim == 1 and offset_page_bases.dtype == torch.uint32,
            lambda: "offset_page_bases must be 1D uint32",
        )
        torch._check(
            offset_local_u16.ndim == 1 and offset_local_u16.dtype == torch.uint16,
            lambda: "offset_local_u16 must be 1D uint16",
        )
        torch._check(
            row_scale.ndim == 1 and row_scale.dtype == torch.float32,
            lambda: f"row_scale must be 1D float32, got {row_scale.dtype} {tuple(row_scale.shape)}",
        )
        torch._check(
            main_plane.device == x.device
            and escape_values.device == x.device
            and offset_page_bases.device == x.device
            and offset_local_u16.device == x.device
            and row_scale.device == x.device,
            lambda: "all afp8_escape_int7_v2_gemm tensors must be on the same device as x",
        )
        n_out = main_plane.shape[0]
        num_kb = main_plane.shape[1]
        words_per_block = main_plane.shape[2]
        torch._check(
            words_per_block in (16, 32),
            lambda: f"words_per_block must be 16 or 32, got {words_per_block}",
        )
        torch._check(
            num_kb * words_per_block * 8 >= x.shape[1],
            lambda: "main_plane K capacity smaller than activation K",
        )
        num_blocks = n_out * num_kb
        torch._check(
            offset_local_u16.shape[0] == num_blocks + 1,
            lambda: f"offset_local_u16 length != N * kb + 1 ({num_blocks + 1})",
        )
        torch._check(
            offset_page_bases.shape[0] == (num_blocks // 64) + 1,
            lambda: f"offset_page_bases length != {(num_blocks // 64) + 1}",
        )
        torch._check(
            row_scale.shape[0] == n_out,
            lambda: f"row_scale length {row_scale.shape[0]} != N ({n_out})",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 1 and input_scale.shape[0] == x.shape[1],
                lambda: f"input_scale must be 1D [K], got {tuple(input_scale.shape)}",
            )
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.device == x.device,
                lambda: f"input_scale device {input_scale.device} != x device {x.device}",
            )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::afp8_escape_int7_v2_moe_gemm")
    def _afp8_escape_int7_v2_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        offset_page_bases: torch.Tensor,
        offset_local_u16: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.ndim == 1 and slot_ids.dtype == torch.int32,
            lambda: "slot_ids must be 1D [P] int32",
        )
        torch._check(
            main_plane.ndim == 4 and main_plane.dtype == torch.uint32,
            lambda: (
                f"main_plane must be 4D uint32 [E_b, N, kb, 32], got "
                f"{main_plane.dtype} {tuple(main_plane.shape)}"
            ),
        )
        torch._check(
            escape_values.ndim == 1 and escape_values.dtype == torch.uint8,
            lambda: "escape_values must be 1D uint8",
        )
        torch._check(
            escape_values.numel() >= 4 and (escape_values.numel() % 4) == 0,
            lambda: (
                f"escape_values must be >= 4 bytes and 4-byte aligned, got {escape_values.numel()}"
            ),
        )
        torch._check(
            offset_page_bases.ndim == 1 and offset_page_bases.dtype == torch.uint32,
            lambda: "offset_page_bases must be 1D uint32",
        )
        torch._check(
            offset_local_u16.ndim == 1 and offset_local_u16.dtype == torch.uint16,
            lambda: "offset_local_u16 must be 1D uint16",
        )
        torch._check(
            row_scale.ndim == 2 and row_scale.dtype == torch.float32,
            lambda: f"row_scale must be 2D float32 [E_b, N], got {row_scale.dtype}",
        )
        torch._check(
            slot_ids.device == x.device
            and main_plane.device == x.device
            and escape_values.device == x.device
            and offset_page_bases.device == x.device
            and offset_local_u16.device == x.device
            and row_scale.device == x.device,
            lambda: "all afp8_escape_int7_v2_moe_gemm tensors must be on the same device as x",
        )
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        num_kb = main_plane.shape[2]
        words_per_block = main_plane.shape[3]
        torch._check(
            words_per_block == 32,
            lambda: (
                f"afp8_escape_int7_v2_moe_gemm requires words_per_block=32, got {words_per_block}"
            ),
        )
        torch._check(
            (x.shape[1] % 32) == 0,
            lambda: f"afp8_escape_int7_v2_moe_gemm requires K % 32 == 0, got K={x.shape[1]}",
        )
        torch._check(
            e_b <= 512,
            lambda: f"afp8_escape_int7_v2_moe_gemm requires E_b <= 512, got {e_b}",
        )
        if e_b > 0:
            total_blocks = e_b * n_out * num_kb
            torch._check(
                offset_local_u16.shape[0] == total_blocks + 1,
                lambda: "offset_local_u16 length != E_b * N * kb + 1",
            )
            torch._check(
                offset_page_bases.shape[0] == (total_blocks // 64) + 1,
                lambda: "offset_page_bases length != (E_b * N * kb) // 64 + 1",
            )
            torch._check(
                num_kb * 256 >= x.shape[1],
                lambda: "main_plane K capacity smaller than activation K",
            )
        else:
            torch._check(
                offset_local_u16.shape[0] <= 1 and offset_page_bases.shape[0] <= 1,
                lambda: "offset tensors for E_b == 0 must have length <= 1",
            )
        torch._check(
            row_scale.shape[0] == e_b and row_scale.shape[1] == n_out,
            lambda: "row_scale must be 2D [E_b, N]",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 2
                and input_scale.shape[0] == e_b
                and input_scale.shape[1] == x.shape[1]
                and input_scale.dtype == torch.bfloat16
                and input_scale.device == x.device,
                lambda: "input_scale must be 2D [E_b, K] bfloat16 on same device as x",
            )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1
                and token_indices.shape[0] == slot_ids.shape[0]
                and token_indices.dtype == torch.int32
                and token_indices.device == x.device,
                lambda: "token_indices must be 1D [P] int32 on same device as x",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
        return torch.empty((slot_ids.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::afp8_escape_int7_v2_moe_gemm_out")
    def _afp8_escape_int7_v2_moe_gemm_out_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        offset_page_bases: torch.Tensor,
        offset_local_u16: torch.Tensor,
        row_scale: torch.Tensor,
        out: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        skip_invalid_zero: bool = False,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del skip_invalid_zero
        _afp8_escape_int7_v2_moe_gemm_fake(
            x,
            slot_ids,
            main_plane,
            escape_values,
            offset_page_bases,
            offset_local_u16,
            row_scale,
            input_scale,
            token_indices,
            top_k,
        )
        p_len = slot_ids.shape[0]
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        torch._check(
            out.ndim == 2 and out.shape[0] == p_len and out.shape[1] == n_out,
            lambda: f"out shape must match [{p_len}, {n_out}], got {tuple(out.shape)}",
        )
        torch._check(
            out.dtype == torch.bfloat16 and out.device == x.device,
            lambda: "out must be bfloat16 on same device as x",
        )
        prebuilt_items = (
            ("active_experts", active_experts, e_b),
            ("group_offsets", group_offsets, e_b + 1),
            ("sorted_pairs", sorted_pairs, p_len),
            ("sorted_tokens", sorted_tokens, p_len),
            ("meta_counts", meta_counts, 2),
        )
        present = sum(1 for _, t, _ in prebuilt_items if t is not None)
        torch._check(
            present in (0, 5),
            lambda: (
                "prebuilt MoE groups require all 5 tensors "
                "(active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts)"
            ),
        )
        if present == 5:
            for name, t, min_len in prebuilt_items:
                assert t is not None
                torch._check(
                    t.ndim == 1
                    and t.dtype == torch.int32
                    and t.device == x.device
                    and t.shape[0] >= min_len,
                    lambda n=name, m=min_len: (
                        f"{n} must be 1D int32 on same device as x with len >= {m}"
                    ),
                )
        return out


def ensure_afp8_prefill_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure ``afp8_prefill`` CUDA operators and FakeTensor impls are registered."""
    global _AFP8_OPS_READY, _AFP8_FAKE_REGISTERED
    if _AFP8_OPS_READY:
        return

    load_afp8_prefill_extension(arch=arch, verbose=verbose)
    if not _AFP8_FAKE_REGISTERED:
        _register_fake_afp8_ops()
        _AFP8_FAKE_REGISTERED = True

    _AFP8_OPS_READY = True


@overload
def escape_int6_esc6_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: EscapeInt6GpuWeight,
    *,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def escape_int6_esc6_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    escape_values: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    *,
    logical_bits: int = 7,
) -> torch.Tensor: ...


def escape_int6_esc6_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: EscapeInt6GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    logical_bits: int = 7,
) -> torch.Tensor:
    """Fused A-FP8 Prefill GEMM for ``escape_int7 (esc6)`` (0-ULP register FP8 E4M3 decode)."""
    if not _AFP8_OPS_READY:
        ensure_afp8_prefill_ops_registered()

    import torch  # noqa: PLC0415

    eff_input_scale = input_scale
    if isinstance(weight, EscapeInt6GpuWeight):
        if weight.escape_value_bits != 6:
            raise ValueError(
                f"escape_int6_esc6_afp8_prefill_gemm requires escape_value_bits=6, "
                f"got {weight.escape_value_bits}"
            )
        main_plane = weight.main_plane
        esc_vals = weight.escape_values
        blk_offsets = weight.block_escape_offsets
        scales = weight.row_scale
        eff_bits = int(weight.logical_bits)
        if eff_input_scale is None:
            eff_input_scale = weight.input_scale
    else:
        if escape_values is None or block_escape_offsets is None or row_scale is None:
            raise TypeError(
                "escape_int6_esc6_afp8_prefill_gemm expects either (x, EscapeInt6GpuWeight) or "
                "(x, main_plane, escape_values, block_escape_offsets, row_scale[, input_scale])"
            )
        main_plane = weight
        esc_vals = escape_values
        blk_offsets = block_escape_offsets
        scales = row_scale
        eff_bits = int(logical_bits)

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    sc: torch.Tensor | None = None
    if eff_input_scale is not None:
        sc = (
            eff_input_scale
            if eff_input_scale.dtype == torch.bfloat16
            else eff_input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.escape_int6_esc6_afp8_prefill_gemm(
            x_2d, main_plane, esc_vals, blk_offsets, scales, sc, eff_bits
        )

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.escape_int6_esc6_afp8_prefill_gemm(
        x_2d, main_plane, esc_vals, blk_offsets, scales, sc, eff_bits
    )
    return y_2d.reshape(*orig_shape[:-1], main_plane.shape[0])


@overload
def bitmap_fp8_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: BitmapFp8GpuWeight,
) -> torch.Tensor: ...


@overload
def bitmap_fp8_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    exp_bitmap: torch.Tensor,
    exp_dict: torch.Tensor,
    escape_exps: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    group_scales: torch.Tensor,
) -> torch.Tensor: ...


def bitmap_fp8_afp8_prefill_gemm(
    x: torch.Tensor,
    weight: BitmapFp8GpuWeight | torch.Tensor,
    exp_bitmap: torch.Tensor | None = None,
    exp_dict: torch.Tensor | None = None,
    escape_exps: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
    group_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused A-FP8 Prefill GEMM for ``bitmap_fp8`` (0-ULP register FP8 E4M3 decode)."""
    if not _AFP8_OPS_READY:
        ensure_afp8_prefill_ops_registered()

    import torch  # noqa: PLC0415

    if isinstance(weight, BitmapFp8GpuWeight):
        if weight.group_size != 128 and weight.group_scales.shape[1] != 1:
            raise ValueError(
                f"bitmap_fp8_afp8_prefill_gemm requires group_size=128 (or per-channel scale), "
                f"got group_size={weight.group_size}"
            )
        sm = weight.sign_mant
        bm = weight.exp_bitmap
        ed = weight.exp_dict
        ee = weight.escape_exps
        bo = weight.block_escape_offsets
        gs = weight.group_scales
    else:
        if (
            exp_bitmap is None
            or exp_dict is None
            or escape_exps is None
            or block_escape_offsets is None
            or group_scales is None
        ):
            raise TypeError(
                "bitmap_fp8_afp8_prefill_gemm expects either (x, BitmapFp8GpuWeight) or "
                "(x, sign_mant, exp_bitmap, exp_dict, escape_exps, block_escape_offsets, "
                "group_scales)"
            )
        sm = weight
        bm = exp_bitmap
        ed = exp_dict
        ee = escape_exps
        bo = block_escape_offsets
        gs = group_scales

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.bitmap_fp8_afp8_prefill_gemm(x_2d, sm, bm, ed, ee, bo, gs)

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.bitmap_fp8_afp8_prefill_gemm(x_2d, sm, bm, ed, ee, bo, gs)
    return y_2d.reshape(*orig_shape[:-1], sm.shape[0])


def escape_int6_esc6_afp8_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    *,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    logical_bits: int = 7,
) -> torch.Tensor:
    """Fused A-FP8 Grouped MoE GEMM for ``escape_int7 (esc6)`` (SM89+/SM120).

    Performs pure-ALU 0-ULP ``esc6 -> FP8 E4M3`` decoding in registers paired with
    per-64-K-block in-register dynamic FP8 activation quantization (fusing optional
    per-expert ``input_scale``) feeding ``mma.sync.aligned.m16n8k32.e4m3``.
    """
    if not _AFP8_OPS_READY:
        ensure_afp8_prefill_ops_registered()

    import torch  # noqa: PLC0415

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    slots_i32 = (
        slot_ids
        if slot_ids.dtype == torch.int32 and slot_ids.is_contiguous()
        else slot_ids.to(dtype=torch.int32).contiguous()
    )
    sc: torch.Tensor | None = None
    if input_scale is not None:
        sc = (
            input_scale
            if input_scale.dtype == torch.bfloat16
            else input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()
    tok_i32: torch.Tensor | None = None
    if token_indices is not None:
        tok_i32 = (
            token_indices
            if token_indices.dtype == torch.int32 and token_indices.is_contiguous()
            else token_indices.to(dtype=torch.int32).contiguous()
        )
    return torch.ops.bitloom.escape_int6_esc6_afp8_moe_gemm(
        x_2d,
        slots_i32,
        main_plane,
        escape_values,
        block_escape_offsets,
        row_scale,
        sc,
        tok_i32,
        int(top_k),
        int(logical_bits),
    )


@overload
def afp8_escape_int7_v2_gemm(
    x: torch.Tensor,
    weight: EscapeInt7V2GpuWeight,
    *,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def afp8_escape_int7_v2_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    escape_values: torch.Tensor,
    offset_page_bases: torch.Tensor,
    offset_local_u16: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor: ...


def afp8_escape_int7_v2_gemm(
    x: torch.Tensor,
    weight: EscapeInt7V2GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    offset_page_bases: torch.Tensor | None = None,
    offset_local_u16: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused A-FP8 Prefill GEMM for Format v2 ``escape_int7_v2`` (0-ULP ALU FP8 E4M3 decode)."""
    if not _AFP8_OPS_READY:
        ensure_afp8_prefill_ops_registered()

    import torch  # noqa: PLC0415

    eff_input_scale = input_scale
    if isinstance(weight, EscapeInt7V2GpuWeight):
        main_plane = weight.main_plane
        esc_vals = weight.escape_values
        page_bases = weight.offset_page_bases
        local_u16 = weight.offset_local_u16
        scales = weight.row_scale
        if eff_input_scale is None:
            eff_input_scale = weight.input_scale
    else:
        if (
            escape_values is None
            or offset_page_bases is None
            or offset_local_u16 is None
            or row_scale is None
        ):
            raise TypeError(
                "afp8_escape_int7_v2_gemm expects either (x, EscapeInt7V2GpuWeight) or "
                "(x, main_plane, escape_values, offset_page_bases, offset_local_u16, "
                "row_scale[, input_scale])"
            )
        main_plane = weight
        esc_vals = escape_values
        page_bases = offset_page_bases
        local_u16 = offset_local_u16
        scales = row_scale

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    sc: torch.Tensor | None = None
    if eff_input_scale is not None:
        sc = (
            eff_input_scale
            if eff_input_scale.dtype == torch.bfloat16
            else eff_input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.afp8_escape_int7_v2_gemm(
            x_2d, main_plane, esc_vals, page_bases, local_u16, scales, sc
        )

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.afp8_escape_int7_v2_gemm(
        x_2d, main_plane, esc_vals, page_bases, local_u16, scales, sc
    )
    return y_2d.reshape(*orig_shape[:-1], main_plane.shape[0])


def afp8_escape_int7_v2_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    offset_page_bases: torch.Tensor,
    offset_local_u16: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    *,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    out: torch.Tensor | None = None,
    skip_invalid_zero: bool = False,
    prebuilt_groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    use_pairs_as_tokens: bool = False,
) -> torch.Tensor:
    """Fused A-FP8 Grouped MoE GEMM for Format v2 ``escape_int7_v2`` (SM89+/SM120).

    Performs pure-ALU 0-ULP ``escape_int7_v2 (4/5/6-bit LSB-sign) -> FP8 E4M3`` decoding
    in registers paired with L2-resident 1x routed activation pre-quantization feeding
    ``mma.sync.aligned.m16n8k32.e4m3``. When ``prebuilt_groups`` (the 5-tensor output of
    :func:`escape_int6_moe_build_groups`) is provided, skips duplicate expert-group
    construction and reuses the prebuilt groups directly with zero host sync.
    """
    if not _AFP8_OPS_READY:
        ensure_afp8_prefill_ops_registered()

    import torch  # noqa: PLC0415

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    slots_i32 = (
        slot_ids
        if slot_ids.dtype == torch.int32 and slot_ids.is_contiguous()
        else slot_ids.to(dtype=torch.int32).contiguous()
    )
    sc: torch.Tensor | None = None
    if input_scale is not None:
        sc = (
            input_scale
            if input_scale.dtype == torch.bfloat16
            else input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()
    tok_i32: torch.Tensor | None = None
    eff_top_k = int(top_k)
    if use_pairs_as_tokens:
        tok_i32 = None
        eff_top_k = 1
    elif token_indices is not None:
        tok_i32 = (
            token_indices
            if token_indices.dtype == torch.int32 and token_indices.is_contiguous()
            else token_indices.to(dtype=torch.int32).contiguous()
        )

    use_out_op = out is not None or skip_invalid_zero or prebuilt_groups is not None
    if use_out_op:
        out_buf = (
            out
            if out is not None
            else torch.empty(
                (slots_i32.shape[0], main_plane.shape[1]),
                dtype=x_2d.dtype,
                device=x_2d.device,
            )
        )
        if prebuilt_groups is not None:
            ae, go, sp, st, mc = prebuilt_groups
            eff_st = sp if use_pairs_as_tokens else st
        else:
            ae = go = sp = eff_st = mc = None
        return torch.ops.bitloom.afp8_escape_int7_v2_moe_gemm_out(
            x_2d,
            slots_i32,
            main_plane,
            escape_values,
            offset_page_bases,
            offset_local_u16,
            row_scale,
            out_buf,
            sc,
            tok_i32,
            eff_top_k,
            bool(skip_invalid_zero),
            ae,
            go,
            sp,
            eff_st,
            mc,
        )

    return torch.ops.bitloom.afp8_escape_int7_v2_moe_gemm(
        x_2d,
        slots_i32,
        main_plane,
        escape_values,
        offset_page_bases,
        offset_local_u16,
        row_scale,
        sc,
        tok_i32,
        eff_top_k,
    )
