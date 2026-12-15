"""FakeTensor (`@torch.library.register_fake`) registrations for escape_int6 & MoE ops.

All PyTorch imports are deferred to keep the pure-CPU workspace gate free of `torch`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _register_fake_escape_int6_gemm() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::escape_int6_gemm")
    def _escape_int6_gemm_fake(
        x: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(
            main_plane.ndim == 3,
            lambda: f"main_plane must be 3D [N, kb, words], got {tuple(main_plane.shape)}",
        )
        torch._check(
            escape_values.ndim == 1,
            lambda: f"escape_values must be 1D, got {tuple(escape_values.shape)}",
        )
        torch._check(
            block_escape_offsets.ndim == 1,
            lambda: (
                "block_escape_offsets must be 1D [N * kb + 1], "
                f"got {tuple(block_escape_offsets.shape)}"
            ),
        )
        torch._check(
            row_scale.ndim == 1,
            lambda: f"row_scale must be 1D, got {tuple(row_scale.shape)}",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        n_out = main_plane.shape[0]
        num_kb = main_plane.shape[1]
        torch._check(
            block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: (
                f"block_escape_offsets length {block_escape_offsets.shape[0]} "
                f"!= N * kb + 1 ({n_out * num_kb + 1})"
            ),
        )
        torch._check(
            row_scale.shape[0] == n_out,
            lambda: f"row_scale length {row_scale.shape[0]} != N ({n_out})",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 1,
                lambda: f"input_scale must be 1D [K], got {tuple(input_scale.shape)}",
            )
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.shape[0] == x.shape[1],
                lambda: f"input_scale length {input_scale.shape[0]} != K ({x.shape[1]})",
            )
            torch._check(
                input_scale.device == x.device,
                lambda: f"input_scale device {input_scale.device} != x device {x.device}",
            )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int6_esc6_gemm")
    def _escape_int6_esc6_gemm_fake(
        x: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        logical_bits: int = 7,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(
            main_plane.ndim == 3,
            lambda: f"main_plane must be 3D [N, kb, words], got {tuple(main_plane.shape)}",
        )
        torch._check(
            escape_values.ndim == 1,
            lambda: f"escape_values must be 1D, got {tuple(escape_values.shape)}",
        )
        torch._check(
            escape_values.dtype == torch.uint8,
            lambda: f"escape_values for esc6 must be uint8, got {escape_values.dtype}",
        )
        torch._check(
            logical_bits in (6, 7),
            lambda: f"logical_bits must be 6 or 7, got {logical_bits}",
        )
        torch._check(
            block_escape_offsets.ndim == 1,
            lambda: (
                "block_escape_offsets must be 1D [N * kb + 1], "
                f"got {tuple(block_escape_offsets.shape)}"
            ),
        )
        torch._check(
            row_scale.ndim == 1,
            lambda: f"row_scale must be 1D, got {tuple(row_scale.shape)}",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        n_out = main_plane.shape[0]
        num_kb = main_plane.shape[1]
        torch._check(
            block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: (
                f"block_escape_offsets length {block_escape_offsets.shape[0]} "
                f"!= N * kb + 1 ({n_out * num_kb + 1})"
            ),
        )
        torch._check(
            row_scale.shape[0] == n_out,
            lambda: f"row_scale length {row_scale.shape[0]} != N ({n_out})",
        )
        if input_scale is not None:
            torch._check(
                input_scale.ndim == 1,
                lambda: f"input_scale must be 1D [K], got {tuple(input_scale.shape)}",
            )
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.shape[0] == x.shape[1],
                lambda: f"input_scale length {input_scale.shape[0]} != K ({x.shape[1]})",
            )
            torch._check(
                input_scale.device == x.device,
                lambda: f"input_scale device {input_scale.device} != x device {x.device}",
            )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int7_v2_gemm")
    def _escape_int7_v2_gemm_fake(
        x: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        offset_page_bases: torch.Tensor,
        offset_local_u16: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        variant: int = 3,
    ) -> torch.Tensor:
        torch._check(variant in (1, 2, 3), lambda: f"variant must be 1, 2, or 3, got {variant}")
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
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
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            main_plane.device == x.device
            and escape_values.device == x.device
            and offset_page_bases.device == x.device
            and offset_local_u16.device == x.device
            and row_scale.device == x.device,
            lambda: "all escape_int7_v2_gemm tensors must be on the same device as x",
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


def _register_fake_moe_ops() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::escape_int7_v2_moe_gemm")
    def _escape_int7_v2_moe_gemm_fake(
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
        torch._check(slot_ids.ndim == 1, lambda: f"slot_ids must be 1D [P], got {slot_ids.shape}")
        torch._check(
            main_plane.ndim == 4 and main_plane.dtype == torch.uint32,
            lambda: (
                f"main_plane must be 4D uint32 [E_b, N, kb, words], got "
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
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.dtype == torch.int32,
            lambda: f"slot_ids must be int32, got {slot_ids.dtype}",
        )
        torch._check(
            slot_ids.device == x.device
            and main_plane.device == x.device
            and escape_values.device == x.device
            and offset_page_bases.device == x.device
            and offset_local_u16.device == x.device
            and row_scale.device == x.device,
            lambda: "all escape_int7_v2_moe_gemm tensors must be on the same device as x",
        )
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        num_kb = main_plane.shape[2]
        words_per_block = main_plane.shape[3]
        torch._check(
            words_per_block in (16, 32),
            lambda: f"words_per_block must be 16 or 32, got {words_per_block}",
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
                num_kb * words_per_block * 8 >= x.shape[1],
                lambda: "main_plane K capacity smaller than activation K",
            )
        else:
            torch._check(
                offset_local_u16.shape[0] <= 1 and offset_page_bases.shape[0] <= 1,
                lambda: "offset tensors for E_b == 0 must have length <= 1",
            )
        torch._check(
            row_scale.shape[0] == e_b and row_scale.shape[1] == n_out,
            lambda: "row_scale shape != [E_b, N]",
        )
        if input_scale is not None:
            torch._check(input_scale.ndim == 2, lambda: "input_scale must be 2D [E_b, K]")
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.device == x.device,
                lambda: f"input_scale device {input_scale.device} != x device {x.device}",
            )
            torch._check(
                input_scale.shape[0] == e_b and input_scale.shape[1] == x.shape[1],
                lambda: "input_scale shape != [E_b, K]",
            )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1 and token_indices.shape[0] == slot_ids.shape[0],
                lambda: "token_indices must be 1D [P]",
            )
            torch._check(
                token_indices.dtype == torch.int32,
                lambda: f"token_indices must be int32, got {token_indices.dtype}",
            )
            torch._check(
                token_indices.device == x.device,
                lambda: f"token_indices device {token_indices.device} != x device {x.device}",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
            torch._check(
                slot_ids.shape[0] == 0 or slot_ids.shape[0] == x.shape[0] * top_k,
                lambda: "slot_ids length P != M_in * top_k",
            )
        return torch.empty((slot_ids.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int7_v2_moe_gemm_out")
    def _escape_int7_v2_moe_gemm_out_fake(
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
        del skip_invalid_zero, active_experts, group_offsets, sorted_pairs, sorted_tokens
        del meta_counts
        _escape_int7_v2_moe_gemm_fake(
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
        torch._check(
            out.ndim == 2
            and out.shape[0] == slot_ids.shape[0]
            and out.shape[1] == main_plane.shape[1],
            lambda: "out shape must match [P, N]",
        )
        torch._check(out.dtype == torch.bfloat16, lambda: f"out must be bfloat16, got {out.dtype}")
        torch._check(
            out.device == x.device,
            lambda: f"out device {out.device} != x device {x.device}",
        )
        return out

    @torch.library.register_fake("bitloom::escape_int6_moe_build_groups")
    def _escape_int6_moe_build_groups_fake(
        slot_ids: torch.Tensor,
        num_experts: int,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        num_tokens: int = -1,
        hit_counter: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del num_tokens
        torch._check(slot_ids.ndim == 1, lambda: f"slot_ids must be 1D [P], got {slot_ids.shape}")
        torch._check(
            slot_ids.dtype == torch.int32,
            lambda: f"slot_ids must be int32, got {slot_ids.dtype}",
        )
        torch._check(
            1 <= num_experts <= 512,
            lambda: f"num_experts must be in [1, 512], got {num_experts}",
        )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1 and token_indices.shape[0] == slot_ids.shape[0],
                lambda: "token_indices must be 1D [P]",
            )
            torch._check(
                token_indices.dtype == torch.int32,
                lambda: f"token_indices must be int32, got {token_indices.dtype}",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
        if hit_counter is not None:
            torch._check(
                hit_counter.dtype == torch.int32 and hit_counter.numel() == 1,
                lambda: "hit_counter must be a 1-element int32 tensor",
            )
        p_len = slot_ids.shape[0]
        dev = slot_ids.device
        return (
            torch.empty((num_experts,), dtype=torch.int32, device=dev),
            torch.empty((num_experts + 1,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((2,), dtype=torch.int32, device=dev),
        )

    @torch.library.register_fake("bitloom::escape_int6_moe_gemm")
    def _escape_int6_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(slot_ids.ndim == 1, lambda: f"slot_ids must be 1D [P], got {slot_ids.shape}")
        torch._check(
            main_plane.ndim == 4,
            lambda: f"main_plane must be 4D [E_b, N, kb, words], got {tuple(main_plane.shape)}",
        )
        torch._check(escape_values.ndim == 1, lambda: "escape_values must be 1D")
        torch._check(block_escape_offsets.ndim == 1, lambda: "block_escape_offsets must be 1D")
        torch._check(row_scale.ndim == 2, lambda: "row_scale must be 2D [E_b, N]")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.dtype == torch.int32,
            lambda: f"slot_ids must be int32, got {slot_ids.dtype}",
        )
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        num_kb = main_plane.shape[2]
        if e_b > 0:
            torch._check(
                block_escape_offsets.shape[0] == e_b * n_out * num_kb + 1,
                lambda: "block_escape_offsets length != E_b * N * kb + 1",
            )
        torch._check(
            row_scale.shape[0] == e_b and row_scale.shape[1] == n_out,
            lambda: "row_scale shape != [E_b, N]",
        )
        if input_scale is not None:
            torch._check(input_scale.ndim == 2, lambda: "input_scale must be 2D [E_b, K]")
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.shape[0] == e_b and input_scale.shape[1] == x.shape[1],
                lambda: "input_scale shape != [E_b, K]",
            )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1 and token_indices.shape[0] == slot_ids.shape[0],
                lambda: "token_indices must be 1D [P]",
            )
            torch._check(
                token_indices.dtype == torch.int32,
                lambda: f"token_indices must be int32, got {token_indices.dtype}",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
            torch._check(
                slot_ids.shape[0] == 0 or slot_ids.shape[0] == x.shape[0] * top_k,
                lambda: "slot_ids length P != M_in * top_k",
            )
        return torch.empty((slot_ids.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int6_moe_gemm_out")
    def _escape_int6_moe_gemm_out_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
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
        del skip_invalid_zero, active_experts, group_offsets, sorted_pairs, sorted_tokens
        del meta_counts
        _escape_int6_moe_gemm_fake(
            x,
            slot_ids,
            main_plane,
            escape_values,
            block_escape_offsets,
            row_scale,
            input_scale,
            token_indices,
            top_k,
        )
        torch._check(
            out.ndim == 2
            and out.shape[0] == slot_ids.shape[0]
            and out.shape[1] == main_plane.shape[1],
            lambda: "out shape must match [P, N]",
        )
        torch._check(out.dtype == torch.bfloat16, lambda: f"out must be bfloat16, got {out.dtype}")
        torch._check(
            out.device == x.device,
            lambda: f"out device {out.device} != x device {x.device}",
        )
        return out

    @torch.library.register_fake("bitloom::escape_int6_esc6_moe_gemm")
    def _escape_int6_esc6_moe_gemm_fake(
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
        torch._check(slot_ids.ndim == 1, lambda: f"slot_ids must be 1D [P], got {slot_ids.shape}")
        torch._check(
            main_plane.ndim == 4,
            lambda: f"main_plane must be 4D [E_b, N, kb, words], got {tuple(main_plane.shape)}",
        )
        torch._check(escape_values.ndim == 1, lambda: "escape_values must be 1D")
        torch._check(
            escape_values.dtype == torch.uint8,
            lambda: f"escape_values for esc6 must be uint8, got {escape_values.dtype}",
        )
        torch._check(
            logical_bits in (6, 7),
            lambda: f"logical_bits must be 6 or 7, got {logical_bits}",
        )
        torch._check(block_escape_offsets.ndim == 1, lambda: "block_escape_offsets must be 1D")
        torch._check(row_scale.ndim == 2, lambda: "row_scale must be 2D [E_b, N]")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.dtype == torch.int32,
            lambda: f"slot_ids must be int32, got {slot_ids.dtype}",
        )
        e_b = main_plane.shape[0]
        n_out = main_plane.shape[1]
        num_kb = main_plane.shape[2]
        if e_b > 0:
            torch._check(
                block_escape_offsets.shape[0] == e_b * n_out * num_kb + 1,
                lambda: "block_escape_offsets length != E_b * N * kb + 1",
            )
        torch._check(
            row_scale.shape[0] == e_b and row_scale.shape[1] == n_out,
            lambda: "row_scale shape != [E_b, N]",
        )
        if input_scale is not None:
            torch._check(input_scale.ndim == 2, lambda: "input_scale must be 2D [E_b, K]")
            torch._check(
                input_scale.dtype == torch.bfloat16,
                lambda: f"input_scale must be bfloat16, got {input_scale.dtype}",
            )
            torch._check(
                input_scale.shape[0] == e_b and input_scale.shape[1] == x.shape[1],
                lambda: "input_scale shape != [E_b, K]",
            )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1 and token_indices.shape[0] == slot_ids.shape[0],
                lambda: "token_indices must be 1D [P]",
            )
            torch._check(
                token_indices.dtype == torch.int32,
                lambda: f"token_indices must be int32, got {token_indices.dtype}",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
            torch._check(
                slot_ids.shape[0] == 0 or slot_ids.shape[0] == x.shape[0] * top_k,
                lambda: "slot_ids length P != M_in * top_k",
            )
        return torch.empty((slot_ids.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::escape_int6_esc6_moe_gemm_out")
    def _escape_int6_esc6_moe_gemm_out_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        main_plane: torch.Tensor,
        escape_values: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        row_scale: torch.Tensor,
        out: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        logical_bits: int = 7,
        skip_invalid_zero: bool = False,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del skip_invalid_zero, active_experts, group_offsets, sorted_pairs, sorted_tokens
        del meta_counts
        _escape_int6_esc6_moe_gemm_fake(
            x,
            slot_ids,
            main_plane,
            escape_values,
            block_escape_offsets,
            row_scale,
            input_scale,
            token_indices,
            top_k,
            logical_bits,
        )
        torch._check(
            out.ndim == 2
            and out.shape[0] == slot_ids.shape[0]
            and out.shape[1] == main_plane.shape[1],
            lambda: "out shape must match [P, N]",
        )
        torch._check(out.dtype == torch.bfloat16, lambda: f"out must be bfloat16, got {out.dtype}")
        torch._check(
            out.device == x.device,
            lambda: f"out device {out.device} != x device {x.device}",
        )
        return out

    @torch.library.register_fake("bitloom::bf16_indexed_moe_gemm")
    def _bf16_indexed_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        weight: torch.Tensor,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        hit_counter: torch.Tensor | None = None,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(slot_ids.ndim == 1, lambda: f"slot_ids must be 1D [P], got {slot_ids.shape}")
        torch._check(
            weight.ndim == 3,
            lambda: f"weight must be 3D [E_s, N, K], got {tuple(weight.shape)}",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            slot_ids.dtype == torch.int32,
            lambda: f"slot_ids must be int32, got {slot_ids.dtype}",
        )
        torch._check(
            weight.dtype == torch.bfloat16,
            lambda: f"weight must be bfloat16, got {weight.dtype}",
        )
        torch._check(
            weight.shape[2] == x.shape[1],
            lambda: f"weight K ({weight.shape[2]}) != x K ({x.shape[1]})",
        )
        if token_indices is not None:
            torch._check(
                token_indices.ndim == 1 and token_indices.shape[0] == slot_ids.shape[0],
                lambda: "token_indices must be 1D [P]",
            )
            torch._check(
                token_indices.dtype == torch.int32,
                lambda: f"token_indices must be int32, got {token_indices.dtype}",
            )
        else:
            torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
            torch._check(
                slot_ids.shape[0] == 0 or slot_ids.shape[0] == x.shape[0] * top_k,
                lambda: "slot_ids length P != M_in * top_k",
            )
        if hit_counter is not None:
            torch._check(
                hit_counter.dtype == torch.int32 and hit_counter.numel() == 1,
                lambda: "hit_counter must be a 1-element int32 tensor",
            )
        return torch.empty((slot_ids.shape[0], weight.shape[1]), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::bf16_indexed_moe_gemm_out")
    def _bf16_indexed_moe_gemm_out_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        token_indices: torch.Tensor | None = None,
        top_k: int = 1,
        hit_counter: torch.Tensor | None = None,
        skip_invalid_zero: bool = False,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del skip_invalid_zero, active_experts, group_offsets, sorted_pairs, sorted_tokens
        del meta_counts
        _bf16_indexed_moe_gemm_fake(x, slot_ids, weight, token_indices, top_k, hit_counter)
        torch._check(
            out.ndim == 2 and out.shape[0] == slot_ids.shape[0] and out.shape[1] == weight.shape[1],
            lambda: "out shape must match [P, N]",
        )
        torch._check(out.dtype == torch.bfloat16, lambda: f"out must be bfloat16, got {out.dtype}")
        torch._check(
            out.device == x.device,
            lambda: f"out device {out.device} != x device {x.device}",
        )
        return out

    @torch.library.register_fake("bitloom::moe_route_prepare")
    def _moe_route_prepare_fake(
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        backbone_slot_map: torch.Tensor,
        super_slot_map: torch.Tensor,
        per_expert_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_pairs = topk_ids.numel()
        torch._check(
            topk_weights.numel() == num_pairs,
            lambda: "topk_weights numel must equal topk_ids numel",
        )
        torch._check(
            backbone_slot_map.ndim == 1 and super_slot_map.ndim == 1,
            lambda: "slot maps must be 1D",
        )
        torch._check(
            backbone_slot_map.shape[0] > 0,
            lambda: "backbone_slot_map must be non-empty (num_experts > 0)",
        )
        torch._check(
            backbone_slot_map.shape[0] == super_slot_map.shape[0],
            lambda: "slot map lengths must match",
        )
        if per_expert_scale is not None:
            torch._check(per_expert_scale.ndim == 1, lambda: "per_expert_scale must be 1D")
            torch._check(
                per_expert_scale.shape[0] == backbone_slot_map.shape[0],
                lambda: "per_expert_scale length must equal num_experts",
            )
        dev = topk_ids.device
        return (
            torch.empty((num_pairs,), dtype=torch.int32, device=dev),
            torch.empty((num_pairs,), dtype=torch.int32, device=dev),
            torch.empty((num_pairs,), dtype=torch.float32, device=dev),
        )

    @torch.library.register_fake("bitloom::moe_gated_act")
    def _moe_gated_act_fake(
        gu: torch.Tensor,
        act_id: int,
        w2_input_scale: torch.Tensor | None = None,
        backbone_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        torch._check(gu.ndim == 2, lambda: f"gu must be 2D [P, 2*I], got {tuple(gu.shape)}")
        torch._check(gu.dtype == torch.bfloat16, lambda: f"gu must be bfloat16, got {gu.dtype}")
        torch._check(gu.shape[1] % 2 == 0, lambda: "gu last dim must be even")
        torch._check(act_id in (0, 1, 2), lambda: f"act_id must be 0, 1, or 2, got {act_id}")
        if w2_input_scale is not None:
            torch._check(
                backbone_slots is not None,
                lambda: "backbone_slots must be provided when w2_input_scale is set",
            )
            torch._check(
                w2_input_scale.ndim == 2,
                lambda: f"w2_input_scale must be 2D [E_b, I], got {tuple(w2_input_scale.shape)}",
            )
            torch._check(
                w2_input_scale.dtype == torch.bfloat16,
                lambda: f"w2_input_scale must be bfloat16, got {w2_input_scale.dtype}",
            )
            torch._check(
                w2_input_scale.shape[1] == gu.shape[1] // 2,
                lambda: "w2_input_scale last dim must match inter",
            )
            assert backbone_slots is not None
            torch._check(
                backbone_slots.dtype == torch.int32,
                lambda: f"backbone_slots must be int32, got {backbone_slots.dtype}",
            )
            torch._check(
                backbone_slots.numel() == gu.shape[0],
                lambda: "backbone_slots numel must equal gu.shape[0]",
            )
        return torch.empty((gu.shape[0], gu.shape[1] // 2), dtype=gu.dtype, device=gu.device)

    @torch.library.register_fake("bitloom::moe_weighted_combine")
    def _moe_weighted_combine_fake(
        b_out: torch.Tensor,
        s_out: torch.Tensor | None,
        eff_weights: torch.Tensor,
        top_k: int,
        backbone_slots: torch.Tensor | None = None,
        super_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        torch._check(b_out.ndim == 2, lambda: f"b_out must be 2D [P, H], got {tuple(b_out.shape)}")
        torch._check(top_k >= 1, lambda: f"top_k must be >= 1, got {top_k}")
        torch._check(b_out.shape[0] % top_k == 0, lambda: "P must be divisible by top_k")
        if s_out is not None:
            torch._check(s_out.shape == b_out.shape, lambda: "s_out shape must match b_out")
        torch._check(
            eff_weights.numel() == b_out.shape[0],
            lambda: "eff_weights numel must equal P",
        )
        if backbone_slots is not None:
            torch._check(
                backbone_slots.numel() == b_out.shape[0],
                lambda: "backbone_slots numel must equal P",
            )
            torch._check(
                backbone_slots.dtype == torch.int32,
                lambda: f"backbone_slots must be int32, got {backbone_slots.dtype}",
            )
        if super_slots is not None:
            torch._check(
                super_slots.numel() == b_out.shape[0],
                lambda: "super_slots numel must equal P",
            )
            torch._check(
                super_slots.dtype == torch.int32,
                lambda: f"super_slots must be int32, got {super_slots.dtype}",
            )
        return torch.empty(
            (b_out.shape[0] // top_k, b_out.shape[1]), dtype=b_out.dtype, device=b_out.device
        )


def _register_fake_lut5_sel_ops() -> None:
    """Register `torch.library.register_fake` metadata for all 7 `bitloom::lut5_sel_*` ops."""
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::lut5_sel_pack")
    def _lut5_sel_pack_fake(
        mag_idx: torch.Tensor,
        sign_bits: torch.Tensor,
        sel_idx: torch.Tensor,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch._check(
            mag_idx.ndim in (2, 3),
            lambda: f"mag_idx must be 2D or 3D, got {tuple(mag_idx.shape)}",
        )
        torch._check(
            sign_bits.shape == mag_idx.shape,
            lambda: "sign_bits shape must match mag_idx",
        )
        torch._check(
            group_size in (32, 64),
            lambda: f"group_size must be 32 or 64, got {group_size}",
        )
        dev = mag_idx.device
        is_3d = mag_idx.ndim == 3
        n_rows = mag_idx.shape[1] if is_3d else mag_idx.shape[0]
        k_cols = mag_idx.shape[2] if is_3d else mag_idx.shape[1]
        num_n16 = (n_rows + 15) // 16
        num_k64 = (k_cols + 63) // 64
        prefix_dims = (mag_idx.shape[0],) if is_3d else ()
        q_mag = torch.empty((*prefix_dims, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev)
        q_sign = torch.empty((*prefix_dims, num_n16, num_k64, 32), dtype=torch.uint32, device=dev)
        sel_shape = (
            (*prefix_dims, num_n16, num_k64, 8)
            if group_size == 64
            else (*prefix_dims, num_n16, num_k64, 8, 2)
        )
        q_sel = torch.empty(sel_shape, dtype=torch.uint8, device=dev)
        return q_mag, q_sign, q_sel

    @torch.library.register_fake("bitloom::lut5_sel_dequant_fp8")
    def _lut5_sel_dequant_fp8_fake(
        q_mag: torch.Tensor,
        q_sign: torch.Tensor,
        q_sel: torch.Tensor,
        out_features: int,
        in_features: int,
        group_size: int,
    ) -> torch.Tensor:
        del q_sign, q_sel
        torch._check(q_mag.ndim in (4, 5), lambda: f"q_mag must be 4D or 5D, got {q_mag.ndim}D")
        torch._check(
            group_size in (32, 64), lambda: f"group_size must be 32 or 64, got {group_size}"
        )
        shape = (
            (q_mag.shape[0], out_features, in_features)
            if q_mag.ndim == 5
            else (out_features, in_features)
        )
        return torch.empty(shape, dtype=torch.uint8, device=q_mag.device)

    @torch.library.register_fake("bitloom::lut5_sel_dequant_bf16")
    def _lut5_sel_dequant_bf16_fake(
        q_mag: torch.Tensor,
        q_sign: torch.Tensor,
        q_sel: torch.Tensor,
        row_scale: torch.Tensor | None,
        out_features: int,
        in_features: int,
        group_size: int,
    ) -> torch.Tensor:
        del q_sign, q_sel, row_scale
        torch._check(q_mag.ndim in (4, 5), lambda: f"q_mag must be 4D or 5D, got {q_mag.ndim}D")
        torch._check(
            group_size in (32, 64), lambda: f"group_size must be 32 or 64, got {group_size}"
        )
        shape = (
            (q_mag.shape[0], out_features, in_features)
            if q_mag.ndim == 5
            else (out_features, in_features)
        )
        return torch.empty(shape, dtype=torch.bfloat16, device=q_mag.device)

    @torch.library.register_fake("bitloom::lut5_sel_gemm")
    def _lut5_sel_gemm_fake(
        x: torch.Tensor,
        q_mag: torch.Tensor,
        q_sign: torch.Tensor,
        q_sel: torch.Tensor,
        row_scale: torch.Tensor,
        group_size: int = 32,
        lut_mode: int = 0,
    ) -> torch.Tensor:
        del q_sign, q_sel, lut_mode
        torch._check(x.ndim >= 2, lambda: f"x must have ndim >= 2, got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(q_mag.ndim == 4, lambda: f"q_mag must be 4D, got {tuple(q_mag.shape)}")
        torch._check(row_scale.ndim == 1, lambda: f"row_scale must be 1D, got {row_scale.ndim}D")
        torch._check(
            group_size in (32, 64), lambda: f"group_size must be 32 or 64, got {group_size}"
        )
        return torch.empty(
            (*x.shape[:-1], row_scale.shape[0]), dtype=torch.bfloat16, device=x.device
        )

    @torch.library.register_fake("bitloom::lut5_sel_afp8_gemm")
    def _lut5_sel_afp8_gemm_fake(
        x: torch.Tensor,
        q_mag: torch.Tensor,
        q_sign: torch.Tensor,
        q_sel: torch.Tensor,
        row_scale: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        group_size: int = 32,
        lut_mode: int = 0,
    ) -> torch.Tensor:
        del q_sign, q_sel, x_scale, lut_mode
        torch._check(x.ndim >= 2, lambda: f"x must have ndim >= 2, got {tuple(x.shape)}")
        torch._check(
            x.dtype in (torch.bfloat16, torch.uint8),
            lambda: f"x must be bfloat16 or uint8, got {x.dtype}",
        )
        torch._check(q_mag.ndim == 4, lambda: f"q_mag must be 4D, got {tuple(q_mag.shape)}")
        torch._check(row_scale.ndim == 1, lambda: f"row_scale must be 1D, got {row_scale.ndim}D")
        torch._check(
            group_size in (32, 64), lambda: f"group_size must be 32 or 64, got {group_size}"
        )
        return torch.empty(
            (*x.shape[:-1], row_scale.shape[0]), dtype=torch.bfloat16, device=x.device
        )

    @torch.library.register_fake("bitloom::lut5_sel_moe_build_groups")
    def _lut5_sel_moe_build_groups_fake(
        slot_ids: torch.Tensor,
        token_indices: torch.Tensor | None,
        num_experts: int,
        num_tokens: int,
        top_k: int = 1,
    ) -> list[torch.Tensor]:
        del token_indices, num_tokens, top_k
        torch._check(
            1 <= num_experts <= 512,
            lambda: f"num_experts must be in [1, 512], got {num_experts}",
        )
        p_len = slot_ids.numel()
        dev = slot_ids.device
        return [
            torch.empty((num_experts,), dtype=torch.int32, device=dev),
            torch.empty((num_experts + 1,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((2,), dtype=torch.int32, device=dev),
        ]

    @torch.library.register_fake("bitloom::lut5_sel_moe_gemm")
    def _lut5_sel_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        q_mag: torch.Tensor,
        q_sign: torch.Tensor,
        q_sel: torch.Tensor,
        row_scales: torch.Tensor,
        group_size: int = 64,
        top_k: int = 1,
        token_indices: torch.Tensor | None = None,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
        skip_invalid_zero: bool = False,
        geom_override: int = 0,
        lut_mode: int = 0,
    ) -> torch.Tensor:
        del q_sign, q_sel, top_k, token_indices
        del active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts
        del skip_invalid_zero, geom_override, lut_mode
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(q_mag.ndim == 5, lambda: f"q_mag must be 5D, got {tuple(q_mag.shape)}")
        torch._check(
            row_scales.ndim == 2,
            lambda: f"row_scales must be 2D [E_b, N], got {tuple(row_scales.shape)}",
        )
        torch._check(
            group_size in (32, 64), lambda: f"group_size must be 32 or 64, got {group_size}"
        )
        return torch.empty(
            (slot_ids.numel(), row_scales.shape[1]), dtype=torch.bfloat16, device=x.device
        )


def _register_fake_lut4_silver_ops() -> None:
    """Register `torch.library.register_fake` metadata for all 6 `bitloom::lut4_silver_*` ops."""
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::lut4_silver_pack")
    def _lut4_silver_pack_fake(
        nibbles: torch.Tensor,
        selectors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del selectors
        torch._check(
            nibbles.ndim in (2, 3),
            lambda: f"nibbles must be 2D or 3D, got {tuple(nibbles.shape)}",
        )
        dev = nibbles.device
        is_3d = nibbles.ndim == 3
        n_rows = nibbles.shape[1] if is_3d else nibbles.shape[0]
        k_cols = nibbles.shape[2] if is_3d else nibbles.shape[1]
        num_n16 = (n_rows + 15) // 16
        num_k64 = (k_cols + 63) // 64
        prefix_dims = (nibbles.shape[0],) if is_3d else ()
        q_nib = torch.empty((*prefix_dims, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev)
        q_sel = torch.empty((*prefix_dims, num_n16, num_k64, 11), dtype=torch.uint32, device=dev)
        return q_nib, q_sel

    @torch.library.register_fake("bitloom::lut4_silver_dequant_fp8")
    def _lut4_silver_dequant_fp8_fake(
        q_nib: torch.Tensor,
        q_sel: torch.Tensor,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        del q_sel
        torch._check(q_nib.ndim in (4, 5), lambda: f"q_nib must be 4D or 5D, got {q_nib.ndim}D")
        shape = (
            (q_nib.shape[0], out_features, in_features)
            if q_nib.ndim == 5
            else (out_features, in_features)
        )
        return torch.empty(shape, dtype=torch.uint8, device=q_nib.device)

    @torch.library.register_fake("bitloom::lut4_silver_dequant_bf16")
    def _lut4_silver_dequant_bf16_fake(
        q_nib: torch.Tensor,
        q_sel: torch.Tensor,
        row_scale: torch.Tensor | None,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        del q_sel, row_scale
        torch._check(q_nib.ndim in (4, 5), lambda: f"q_nib must be 4D or 5D, got {q_nib.ndim}D")
        shape = (
            (q_nib.shape[0], out_features, in_features)
            if q_nib.ndim == 5
            else (out_features, in_features)
        )
        return torch.empty(shape, dtype=torch.bfloat16, device=q_nib.device)

    @torch.library.register_fake("bitloom::lut4_silver_moe_build_groups")
    def _lut4_silver_moe_build_groups_fake(
        slot_ids: torch.Tensor,
        token_indices: torch.Tensor | None,
        num_experts: int,
        num_tokens: int,
        top_k: int = 1,
    ) -> list[torch.Tensor]:
        del token_indices, num_tokens, top_k
        torch._check(
            1 <= num_experts <= 512,
            lambda: f"num_experts must be in [1, 512], got {num_experts}",
        )
        p_len = slot_ids.numel()
        dev = slot_ids.device
        return [
            torch.empty((num_experts,), dtype=torch.int32, device=dev),
            torch.empty((num_experts + 1,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((p_len,), dtype=torch.int32, device=dev),
            torch.empty((2,), dtype=torch.int32, device=dev),
        ]

    @torch.library.register_fake("bitloom::lut4_silver_moe_gemm")
    def _lut4_silver_moe_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        q_nib: torch.Tensor,
        q_sel: torch.Tensor,
        row_scales: torch.Tensor,
        top_k: int = 1,
        token_indices: torch.Tensor | None = None,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
        skip_invalid_zero: bool = False,
        geom_override: int = 0,
        lut_mode: int = 0,
    ) -> torch.Tensor:
        del q_sel, top_k, token_indices
        del active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts
        del skip_invalid_zero, geom_override, lut_mode
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(q_nib.ndim == 5, lambda: f"q_nib must be 5D, got {tuple(q_nib.shape)}")
        torch._check(
            row_scales.ndim == 2,
            lambda: f"row_scales must be 2D [E_b, N], got {tuple(row_scales.shape)}",
        )
        return torch.empty(
            (slot_ids.numel(), row_scales.shape[1]), dtype=torch.bfloat16, device=x.device
        )

    @torch.library.register_fake("bitloom::lut4_silver_moe_afp8_gemm")
    def _lut4_silver_moe_afp8_gemm_fake(
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        q_nib: torch.Tensor,
        q_sel: torch.Tensor,
        row_scales: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        top_k: int = 1,
        token_indices: torch.Tensor | None = None,
        active_experts: torch.Tensor | None = None,
        group_offsets: torch.Tensor | None = None,
        sorted_pairs: torch.Tensor | None = None,
        sorted_tokens: torch.Tensor | None = None,
        meta_counts: torch.Tensor | None = None,
        skip_invalid_zero: bool = False,
        geom_override: int = 0,
        lut_mode: int = 0,
    ) -> torch.Tensor:
        del q_sel, x_scale, top_k, token_indices
        del active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts
        del skip_invalid_zero, geom_override, lut_mode
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M_in, K], got {tuple(x.shape)}")
        torch._check(
            x.dtype in (torch.bfloat16, torch.uint8),
            lambda: f"x must be bfloat16 or uint8, got {x.dtype}",
        )
        torch._check(q_nib.ndim == 5, lambda: f"q_nib must be 5D, got {tuple(q_nib.shape)}")
        torch._check(
            row_scales.ndim == 2,
            lambda: f"row_scales must be 2D [E_b, N], got {tuple(row_scales.shape)}",
        )
        return torch.empty(
            (slot_ids.numel(), row_scales.shape[1]), dtype=torch.bfloat16, device=x.device
        )
