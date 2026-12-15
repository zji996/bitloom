"""W073 Reverse MoE Fusion tests:
1. Single-pass device-side routing group build & w13/w2 reuse (`escape_int6_moe_build_groups`).
2. Shared `GU[P, 2I]` / `OUT[P, H]` buffers between Backbone & Super Experts (`skip_invalid_zero`).
3. High-parallelism single-input `moe_weighted_combine` with slot masking & `top_k=8` unrolling.
4. Strict bitwise / 1-ULP parity across P=8/24/48/192/384, Super hit 0%/15%/50%, EP `-1` masking,
   `gelu_tanh` & `silu`, FakeTensor meta checks, and CUDA Graph capture/replay.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = pytest.mark.skipif(not _HAS_CUDA_SM80, reason="requires SM>=80 CUDA GPU + PyTorch")


def test_w073_ops_python_signatures_backward_compatible() -> None:
    """Pure-CPU check that ops.py preserves frozen positional args and exposes W073 APIs."""
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_moe_build_groups,
        escape_int6_moe_gemm,
        moe_weighted_combine,
    )

    sig_bg = inspect.signature(escape_int6_moe_build_groups)
    assert list(sig_bg.parameters)[:2] == ["slot_ids", "num_experts"]
    for kw in ("token_indices", "top_k", "num_tokens", "hit_counter"):
        assert kw in sig_bg.parameters

    sig_moe = inspect.signature(escape_int6_moe_gemm)
    assert list(sig_moe.parameters)[:6] == [
        "x",
        "slot_ids",
        "main_plane",
        "escape_values",
        "block_escape_offsets",
        "row_scale",
    ]
    for kw in ("out", "skip_invalid_zero", "prebuilt_groups", "use_pairs_as_tokens"):
        assert kw in sig_moe.parameters
        assert sig_moe.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    sig_bf16 = inspect.signature(bf16_indexed_moe_gemm)
    assert list(sig_bf16.parameters)[:3] == ["x", "slot_ids", "weight"]
    for kw in ("out", "skip_invalid_zero", "prebuilt_groups", "use_pairs_as_tokens"):
        assert kw in sig_bf16.parameters
        assert sig_bf16.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    sig_comb = inspect.signature(moe_weighted_combine)
    assert list(sig_comb.parameters)[:4] == ["b_out", "s_out", "eff_weights", "top_k"]
    for kw in ("backbone_slots", "super_slots"):
        assert kw in sig_comb.parameters
        assert sig_comb.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY


def _assert_bf16_ulp_close(actual, ref, *, max_ulps: int = 1, label: str = "") -> None:
    import torch  # noqa: PLC0415

    assert actual.shape == ref.shape, f"{label}: shape mismatch {actual.shape} vs {ref.shape}"
    assert actual.dtype == ref.dtype == torch.bfloat16
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in actual"
    assert torch.isfinite(ref).all(), f"{label}: non-finite values in ref"

    if torch.equal(actual, ref):
        return

    # Compute ULP distance in bfloat16 (uint16 representation via view)
    a_u16 = actual.view(torch.uint16).to(torch.int32)
    r_u16 = ref.view(torch.uint16).to(torch.int32)

    # Signed-magnitude to monotonic integer order for exact ULP distance
    def _to_ordered(u: torch.Tensor) -> torch.Tensor:
        return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)

    ulp_diff = (_to_ordered(a_u16) - _to_ordered(r_u16)).abs()
    # Treat +0.0 and -0.0 as 0 ULP
    both_zero = (actual == 0) & (ref == 0)
    ulp_diff = torch.where(both_zero, torch.zeros_like(ulp_diff), ulp_diff)
    worst = int(ulp_diff.max().item())
    max_abs = float((actual.float() - ref.float()).abs().max().item())
    assert worst <= max_ulps, (
        f"{label}: max BF16 ULP diff {worst} > {max_ulps} (max_abs_diff={max_abs:.6g})"
    )


def _build_test_moe(
    *,
    num_experts: int = 16,
    hidden_size: int = 512,
    inter_size: int = 256,
    super_ids: tuple[int, ...] = (0, 3),
    activation: str = "gelu_tanh",
    escape_value_bits: int = 6,
    primitive_name: str = "escape_int6",
    use_per_expert_scale: bool = True,
    seed: int = 2026,
):
    import torch  # noqa: PLC0415
    from bitloom_core.schema import (  # noqa: PLC0415
        FormatPrimitive,
        LayerFormatSpec,
        SuperExpertPolicy,
    )
    from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: PLC0415

    torch.manual_seed(seed)
    w13 = (
        torch.randn((num_experts, 2 * inter_size, hidden_size), device="cuda", dtype=torch.bfloat16)
        * 0.04
    )
    w2 = (
        torch.randn((num_experts, hidden_size, inter_size), device="cuda", dtype=torch.bfloat16)
        * 0.04
    )
    pes = (
        torch.linspace(0.85, 1.15, num_experts, device="cuda", dtype=torch.float32)
        if use_per_expert_scale
        else None
    )
    prim = (
        FormatPrimitive.ESCAPE_INT6
        if primitive_name == "escape_int6"
        else FormatPrimitive.BITMAP_BF16_FP8
    )
    spec = LayerFormatSpec(
        primitive=prim,
        logical_bits=7 if prim is FormatPrimitive.ESCAPE_INT6 else 16,
        escape_value_bits=escape_value_bits if prim is FormatPrimitive.ESCAPE_INT6 else 8,
    )
    policy = SuperExpertPolicy(
        enabled=bool(super_ids),
        super_expert_indices={"layers.0.mlp": super_ids} if super_ids else {},
    )
    moe = BitLoomFusedMoEMethod(
        quant_config=None,
        layer_spec=spec,
        prefix="model.layers.0.mlp",
        online_packing=True,
        super_expert_policy=policy,
        activation=activation,
    )
    moe.load_from_bf16_weights(w13, w2, per_expert_scale=pes, activation=activation)
    layer = moe._default_layer
    assert len(layer.bitloom_partition.super_expert_ids) == len(super_ids), (
        f"Expected {len(super_ids)} super experts, got {layer.bitloom_partition.super_expert_ids}"
    )
    return moe, layer


def _make_route_with_hit_rate_and_ep(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    super_ids: tuple[int, ...],
    hit_mode: str,
    ep_mask_frac: float = 0.0,
    all_masked_token: bool = False,
    seed: int = 77,
):
    import torch  # noqa: PLC0415

    g = torch.Generator(device="cpu").manual_seed(seed)
    super_set = set(super_ids)
    bb_ids = [e for e in range(num_experts) if e not in super_set]
    sup_list = list(super_ids)

    ids = torch.empty((num_tokens, top_k), dtype=torch.int32)
    for m in range(num_tokens):
        if all_masked_token and m == num_tokens - 1:
            ids[m].fill_(-1)
            continue
        if hit_mode == "0pct" or not sup_list:
            picks = [bb_ids[int(i)] for i in torch.randint(0, len(bb_ids), (top_k,), generator=g)]
        elif hit_mode == "15pct":
            n_sup = max(1, round(top_k * 0.15)) if (m % 2 == 0 or top_k >= 8) else 0
            picks = [
                sup_list[int(i)] for i in torch.randint(0, len(sup_list), (n_sup,), generator=g)
            ] + [
                bb_ids[int(i)] for i in torch.randint(0, len(bb_ids), (top_k - n_sup,), generator=g)
            ]
        elif hit_mode == "50pct":
            n_sup = top_k // 2
            picks = [
                sup_list[int(i)] for i in torch.randint(0, len(sup_list), (n_sup,), generator=g)
            ] + [
                bb_ids[int(i)] for i in torch.randint(0, len(bb_ids), (top_k - n_sup,), generator=g)
            ]
        else:
            raise ValueError(hit_mode)
        ids[m] = torch.tensor(picks, dtype=torch.int32)

    if ep_mask_frac > 0.0:
        mask = torch.rand((num_tokens, top_k), generator=g) < ep_mask_frac
        ids = torch.where(mask, torch.full_like(ids, -1), ids)

    weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=g, dtype=torch.float32), dim=-1
    )
    return ids.cuda(), weights.cuda()


@_SKIP_GPU
def test_w073_build_groups_and_w13_w2_reuse_parity() -> None:
    """Verify escape_int6_moe_build_groups structure and bit-exact w13 + w2 reuse."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        escape_int6_moe_build_groups,
        escape_int6_moe_gemm,
        moe_gated_act,
    )

    moe, layer = _build_test_moe(num_experts=16, hidden_size=512, inter_size=256, super_ids=(0, 3))
    e_b = len(layer.bitloom_partition.backbone_expert_ids)

    for num_tokens, top_k in ((6, 8), (24, 8), (48, 8)):
        p_len = num_tokens * top_k
        x = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
        ids, _ = _make_route_with_hit_rate_and_ep(
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=16,
            super_ids=(0, 3),
            hit_mode="15pct",
            ep_mask_frac=0.15,
            seed=100 + p_len,
        )
        # Map via layer slot map
        flat = ids.reshape(-1)
        valid = (flat >= 0) & (flat < 16)
        b_slots = torch.where(
            valid,
            layer.bitloom_backbone_slot_map[flat.clamp(0, 15)],
            torch.full_like(flat, -1),
        )

        groups = escape_int6_moe_build_groups(b_slots, e_b, top_k=top_k, num_tokens=num_tokens)
        ae, go, sp, st, mc = groups
        assert ae.shape == (e_b,)
        assert go.shape == (e_b + 1,)
        assert sp.shape == (p_len,)
        assert st.shape == (p_len,)
        assert mc.shape == (2,)

        num_uniq = int(mc[0].item())
        b_cpu = b_slots.cpu().tolist()
        expected_by_exp: dict[int, list[int]] = {}
        for p_idx, sl in enumerate(b_cpu):
            if 0 <= sl < e_b:
                expected_by_exp.setdefault(sl, []).append(p_idx)
        assert num_uniq == len(expected_by_exp)

        ae_cpu = ae[:num_uniq].cpu().tolist()
        go_cpu = go[: num_uniq + 1].cpu().tolist()
        sp_cpu = sp.cpu().tolist()
        st_cpu = st.cpu().tolist()
        assert ae_cpu == sorted(expected_by_exp.keys())
        for u, sl in enumerate(ae_cpu):
            g_s, g_e = go_cpu[u], go_cpu[u + 1]
            got_pairs = sorted(sp_cpu[g_s:g_e])
            assert got_pairs == sorted(expected_by_exp[sl])
            for pos in range(g_s, g_e):
                assert st_cpu[pos] == sp_cpu[pos] // top_k

        # Reference w13 + act + w2 (without prebuilt groups)
        gu_ref = escape_int6_moe_gemm(
            x,
            b_slots,
            layer.bitloom_w13_main_plane,
            layer.bitloom_w13_escape_values,
            layer.bitloom_w13_block_escape_offsets,
            layer.bitloom_w13_row_scale,
            input_scale=layer.bitloom_w13_input_scale,
            top_k=top_k,
            logical_bits=7,
        )
        act_ref = moe_gated_act(gu_ref, "gelu_tanh")
        out_ref = escape_int6_moe_gemm(
            act_ref,
            b_slots,
            layer.bitloom_w2_main_plane,
            layer.bitloom_w2_escape_values,
            layer.bitloom_w2_block_escape_offsets,
            layer.bitloom_w2_row_scale,
            input_scale=layer.bitloom_w2_input_scale,
            top_k=1,
            logical_bits=7,
        )

        # Reused single-pass groups for w13 and w2 (with skip_invalid_zero=False -> zeroed invalid)
        gu_reuse = escape_int6_moe_gemm(
            x,
            b_slots,
            layer.bitloom_w13_main_plane,
            layer.bitloom_w13_escape_values,
            layer.bitloom_w13_block_escape_offsets,
            layer.bitloom_w13_row_scale,
            input_scale=layer.bitloom_w13_input_scale,
            top_k=top_k,
            logical_bits=7,
            prebuilt_groups=groups,
        )
        assert torch.equal(gu_reuse, gu_ref)
        act_reuse = moe_gated_act(gu_reuse, "gelu_tanh")
        out_reuse = escape_int6_moe_gemm(
            act_reuse,
            b_slots,
            layer.bitloom_w2_main_plane,
            layer.bitloom_w2_escape_values,
            layer.bitloom_w2_block_escape_offsets,
            layer.bitloom_w2_row_scale,
            input_scale=layer.bitloom_w2_input_scale,
            top_k=1,
            logical_bits=7,
            prebuilt_groups=groups,
            use_pairs_as_tokens=True,
        )
        assert torch.equal(out_reuse, out_ref)


@_SKIP_GPU
def test_w073_skip_invalid_zero_preserves_other_branch_rows() -> None:
    """Verify skip_invalid_zero=True never overwrites invalid rows across all kernel paths."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import bf16_indexed_moe_gemm, escape_int6_moe_gemm  # noqa: PLC0415

    _, layer = _build_test_moe(num_experts=16, hidden_size=512, inter_size=256, super_ids=(0, 3))
    sentinel = torch.tensor(123.5, device="cuda", dtype=torch.bfloat16)

    # Test P=8 (CP16), P=24 (P32 Fused TC), P=48 (Grouped TC), and BF16 maxl1 + grouped (P=600)
    for num_tokens, top_k in ((1, 8), (3, 8), (6, 8), (75, 8)):
        p_len = num_tokens * top_k
        x = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
        ids, _ = _make_route_with_hit_rate_and_ep(
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=16,
            super_ids=(0, 3),
            hit_mode="50pct",
            ep_mask_frac=0.1,
            seed=300 + p_len,
        )
        flat = ids.reshape(-1)
        valid = (flat >= 0) & (flat < 16)
        b_slots = torch.where(
            valid, layer.bitloom_backbone_slot_map[flat.clamp(0, 15)], torch.full_like(flat, -1)
        )
        s_slots = torch.where(
            valid, layer.bitloom_super_slot_map[flat.clamp(0, 15)], torch.full_like(flat, -1)
        )

        # 1. Backbone escape_int6 with skip_invalid_zero=True preserves sentinel on b_slots < 0
        out_b = torch.full((p_len, 512), float(sentinel), device="cuda", dtype=torch.bfloat16)
        escape_int6_moe_gemm(
            x,
            b_slots,
            layer.bitloom_w13_main_plane,
            layer.bitloom_w13_escape_values,
            layer.bitloom_w13_block_escape_offsets,
            layer.bitloom_w13_row_scale,
            input_scale=layer.bitloom_w13_input_scale,
            top_k=top_k,
            logical_bits=7,
            out=out_b,
            skip_invalid_zero=True,
        )
        inv_b = b_slots < 0
        if inv_b.any():
            assert torch.all(out_b[inv_b] == sentinel)

        # 2. Super bf16_indexed with skip_invalid_zero=True preserves Backbone rows AND hits counter
        hit_cnt = torch.zeros((1,), device="cuda", dtype=torch.int32)
        bf16_indexed_moe_gemm(
            x,
            s_slots,
            layer.bitloom_super_w13,
            top_k=top_k,
            hit_counter=hit_cnt,
            out=out_b,
            skip_invalid_zero=True,
        )
        assert int(hit_cnt.item()) == int((s_slots >= 0).sum().item())

        # Double-invalid rows still hold sentinel; valid rows match independent reference sum
        ref_b = escape_int6_moe_gemm(
            x,
            b_slots,
            layer.bitloom_w13_main_plane,
            layer.bitloom_w13_escape_values,
            layer.bitloom_w13_block_escape_offsets,
            layer.bitloom_w13_row_scale,
            input_scale=layer.bitloom_w13_input_scale,
            top_k=top_k,
            logical_bits=7,
        )
        ref_s = bf16_indexed_moe_gemm(x, s_slots, layer.bitloom_super_w13, top_k=top_k)
        both_inv = (b_slots < 0) & (s_slots < 0)
        any_valid = ~both_inv
        if both_inv.any():
            assert torch.all(out_b[both_inv] == sentinel)
        if any_valid.any():
            assert torch.equal(out_b[any_valid], (ref_b + ref_s)[any_valid])


@_SKIP_GPU
def test_w073_moe_weighted_combine_single_mask_and_nan_safety() -> None:
    """Verify moe_weighted_combine across top_k=2/4/8, vec & scalar H, and NaN invalid rows."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import moe_weighted_combine  # noqa: PLC0415

    torch.manual_seed(404)
    for hidden in (2816, 260):
        for top_k in (2, 4, 8):
            for num_tokens in (1, 3, 6, 24, 48):
                p_len = num_tokens * top_k
                b_out = torch.randn((p_len, hidden), device="cuda", dtype=torch.bfloat16)
                s_out = torch.randn((p_len, hidden), device="cuda", dtype=torch.bfloat16)
                eff_w = torch.rand((p_len,), device="cuda", dtype=torch.float32)

                # Mutually exclusive slot split with EP double `-1` rows
                b_slots = torch.randint(-1, 8, (p_len,), device="cuda", dtype=torch.int32)
                s_slots = torch.where(
                    b_slots >= 0,
                    torch.full_like(b_slots, -1),
                    torch.randint(-1, 2, (p_len,), device="cuda", dtype=torch.int32),
                )
                # Force token 0 (when M>=3, token 2) to have all double -1 rows
                if num_tokens >= 3:
                    b_slots[2 * top_k : 3 * top_k] = -1
                    s_slots[2 * top_k : 3 * top_k] = -1

                b_zeroed = torch.where((b_slots >= 0).unsqueeze(-1), b_out, torch.zeros_like(b_out))
                s_zeroed = torch.where((s_slots >= 0).unsqueeze(-1), s_out, torch.zeros_like(s_out))

                # Poison double -1 rows with NaN to prove combine skips reading them.
                shared = torch.where((b_slots >= 0).unsqueeze(-1), b_out, s_out)
                both_inv = (b_slots < 0) & (s_slots < 0)
                shared = torch.where(
                    both_inv.unsqueeze(-1),
                    torch.full_like(shared, float("nan")),
                    shared,
                )

                got_single = moe_weighted_combine(
                    shared, None, eff_w, top_k, backbone_slots=b_slots, super_slots=s_slots
                )
                ref_dual = moe_weighted_combine(b_zeroed, s_zeroed, eff_w, top_k)
                ref_torch = (
                    (
                        (b_zeroed.float() + s_zeroed.float()).view(num_tokens, top_k, hidden)
                        * eff_w.view(num_tokens, top_k, 1)
                    )
                    .sum(dim=1)
                    .to(torch.bfloat16)
                )

                _assert_bf16_ulp_close(
                    got_single,
                    ref_dual,
                    max_ulps=0,
                    label=f"combine single vs dual H={hidden} tk={top_k} M={num_tokens}",
                )
                _assert_bf16_ulp_close(
                    got_single,
                    ref_torch,
                    max_ulps=1,
                    label=f"combine single vs torch H={hidden} tk={top_k} M={num_tokens}",
                )
                if num_tokens >= 3:
                    assert float(got_single[2].abs().max().item()) == 0.0


def _run_pre_w073_reference_chain(layer, x, topk_weights, topk_ids, activation: str):
    """Pre-W073 Reverse MoE reference chain (separate groups, Super buffers, dual combine)."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_moe_gemm,
        moe_gated_act,
        moe_route_prepare,
        moe_weighted_combine,
    )

    num_topk = int(topk_ids.shape[1])
    partition = layer.bitloom_partition
    e_b = len(partition.backbone_expert_ids)
    m_s = len(partition.super_expert_ids)
    eff_logical_bits = int(getattr(layer, "bitloom_logical_bits", 7))
    pes = getattr(layer, "per_expert_scale", None)

    b_slots, s_slots, eff_weights = moe_route_prepare(
        topk_ids,
        topk_weights,
        layer.bitloom_backbone_slot_map,
        layer.bitloom_super_slot_map,
        pes,
    )
    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)

    b_out = None
    if e_b > 0:
        if getattr(layer, "bitloom_backbone_mode", "escape_int6") == "escape_int6":
            b_gu = escape_int6_moe_gemm(
                x_bf16,
                b_slots,
                layer.bitloom_w13_main_plane,
                layer.bitloom_w13_escape_values,
                layer.bitloom_w13_block_escape_offsets,
                layer.bitloom_w13_row_scale,
                input_scale=layer.bitloom_w13_input_scale,
                top_k=num_topk,
                logical_bits=eff_logical_bits,
            )
            b_act = moe_gated_act(b_gu, activation)
            b_out = escape_int6_moe_gemm(
                b_act,
                b_slots,
                layer.bitloom_w2_main_plane,
                layer.bitloom_w2_escape_values,
                layer.bitloom_w2_block_escape_offsets,
                layer.bitloom_w2_row_scale,
                input_scale=layer.bitloom_w2_input_scale,
                top_k=1,
                logical_bits=eff_logical_bits,
            )
        else:
            b_gu = bf16_indexed_moe_gemm(
                x_bf16, b_slots, layer.bitloom_backbone_bf16_w13, top_k=num_topk
            )
            b_act = moe_gated_act(b_gu, activation)
            b_out = bf16_indexed_moe_gemm(b_act, b_slots, layer.bitloom_backbone_bf16_w2, top_k=1)

    s_out = None
    if m_s > 0:
        s_gu = bf16_indexed_moe_gemm(x_bf16, s_slots, layer.bitloom_super_w13, top_k=num_topk)
        s_act = moe_gated_act(s_gu, activation)
        s_out = bf16_indexed_moe_gemm(s_act, s_slots, layer.bitloom_super_w2, top_k=1)

    if b_out is not None:
        return moe_weighted_combine(b_out, s_out, eff_weights, num_topk)
    if s_out is not None:
        return moe_weighted_combine(s_out, None, eff_weights, num_topk)
    return torch.zeros(
        (int(x_bf16.shape[0]), int(layer.bitloom_hidden_size)),
        dtype=torch.bfloat16,
        device=x_bf16.device,
    )


@_SKIP_GPU
@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
@pytest.mark.parametrize("hit_mode", ["0pct", "15pct", "50pct"])
@pytest.mark.parametrize("num_pairs", [8, 24, 48, 192, 384])
def test_w073_reverse_moe_e2e_parity_matrix(activation: str, hit_mode: str, num_pairs: int) -> None:
    """Reverse MoE parity across P=8/24/48/192/384, Super 0/15/50%, EP -1, gelu_tanh & silu."""
    import torch  # noqa: PLC0415

    top_k = 8
    num_tokens = num_pairs // top_k
    moe, layer = _build_test_moe(
        num_experts=16,
        hidden_size=512,
        inter_size=256,
        super_ids=(0, 3),
        activation=activation,
        escape_value_bits=6,
        seed=500 + num_pairs,
    )

    x = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
    ids, weights = _make_route_with_hit_rate_and_ep(
        num_tokens=num_tokens,
        top_k=top_k,
        num_experts=16,
        super_ids=(0, 3),
        hit_mode=hit_mode,
        ep_mask_frac=0.12,
        all_masked_token=(num_tokens >= 3),
        seed=700 + num_pairs,
    )

    # Poison CUDA allocator pool with NaNs first so any uninitialized buffer read would explode!
    poison = torch.full((num_pairs, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
    del poison

    layer.bitloom_super_hit_count.zero_()
    with torch.no_grad():
        y_fused = moe.apply(layer, x, weights, ids)
        y_pre_w073 = _run_pre_w073_reference_chain(layer, x, weights, ids, activation)
    fused_hits = int(layer.bitloom_super_hit_count.item())

    layer.bitloom_super_hit_count.zero_()
    with torch.enable_grad():
        y_eager = moe.apply(layer, x, weights, ids).detach()
    ref_hits = int(layer.bitloom_super_hit_count.item())

    assert fused_hits == ref_hits, f"super hit count mismatch: {fused_hits} vs {ref_hits}"
    _assert_bf16_ulp_close(
        y_fused,
        y_pre_w073,
        max_ulps=0,
        label=f"E2E vs pre-W073 P={num_pairs} act={activation} hit={hit_mode}",
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            y_fused.float().reshape(1, -1), y_eager.float().reshape(1, -1)
        ).item()
    )
    assert cos > 0.9998, f"cosine vs enable_grad too low: {cos}"
    if num_tokens >= 3:
        assert float(y_fused[-1].abs().max().item()) == 0.0


@_SKIP_GPU
def test_w073_edge_configurations_esc8_bf16_and_branch_only() -> None:
    """Verify esc8 backbone, bf16_fallback backbone, m_s=0 (no Super), and e_b=0 (Super-only)."""
    import torch  # noqa: PLC0415

    configs = [
        {
            "num_experts": 12,
            "super_ids": (0, 2),
            "escape_value_bits": 8,
            "primitive_name": "escape_int6",
        },
        {
            "num_experts": 12,
            "super_ids": (0, 2),
            "escape_value_bits": 6,
            "primitive_name": "bitmap_bf16",
        },
        {
            "num_experts": 12,
            "super_ids": (),
            "escape_value_bits": 6,
            "primitive_name": "escape_int6",
        },
        {
            "num_experts": 4,
            "super_ids": (0, 1, 2, 3),
            "escape_value_bits": 6,
            "primitive_name": "escape_int6",
        },
    ]
    for idx, cfg in enumerate(configs):
        moe, layer = _build_test_moe(
            hidden_size=512, inter_size=256, activation="gelu_tanh", seed=900 + idx, **cfg
        )
        for num_tokens in (3, 12):
            top_k = 4
            x = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
            ids = torch.randint(
                -1, cfg["num_experts"], (num_tokens, top_k), device="cuda", dtype=torch.int32
            )
            weights = torch.softmax(
                torch.randn((num_tokens, top_k), device="cuda", dtype=torch.float32), dim=-1
            )
            with torch.no_grad():
                y_fused = moe.apply(layer, x, weights, ids)
                y_pre_w073 = _run_pre_w073_reference_chain(layer, x, weights, ids, "gelu_tanh")
            _assert_bf16_ulp_close(
                y_fused, y_pre_w073, max_ulps=0, label=f"cfg={idx} M={num_tokens}"
            )


@_SKIP_GPU
def test_w073_cuda_graph_capture_and_dynamic_route_replay() -> None:
    """Verify zero host sync CUDA Graph capture/replay for both P<=32 (P=24) and P>32 (P=192)."""
    import torch  # noqa: PLC0415

    moe, layer = _build_test_moe(
        num_experts=16, hidden_size=512, inter_size=256, super_ids=(0, 3), activation="gelu_tanh"
    )
    top_k = 8

    for num_tokens in (3, 24):  # P=24 (P32 Fused TC) and P=192 (Grouped single-build reuse)
        x_static = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
        ids_static, w_static = _make_route_with_hit_rate_and_ep(
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=16,
            super_ids=(0, 3),
            hit_mode="0pct",
            ep_mask_frac=0.1,
            seed=1100 + num_tokens,
        )

        # Warmup before capture
        with torch.no_grad():
            _ = moe.apply(layer, x_static, w_static, ids_static)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            y_static = moe.apply(layer, x_static, w_static, ids_static)

        # Replay with 3 different routing regimes (0% -> 15% -> 50% + EP all-masked token)
        for step, hit_mode in enumerate(("0pct", "15pct", "50pct")):
            new_x = torch.randn((num_tokens, 512), device="cuda", dtype=torch.bfloat16) * 0.5
            new_ids, new_w = _make_route_with_hit_rate_and_ep(
                num_tokens=num_tokens,
                top_k=top_k,
                num_experts=16,
                super_ids=(0, 3),
                hit_mode=hit_mode,
                ep_mask_frac=0.2,
                all_masked_token=True,
                seed=1200 + num_tokens * 10 + step,
            )
            x_static.copy_(new_x)
            ids_static.copy_(new_ids)
            w_static.copy_(new_w)
            graph.replay()
            torch.cuda.synchronize()

            with torch.no_grad():
                y_ref = _run_pre_w073_reference_chain(
                    layer, x_static, w_static, ids_static, "gelu_tanh"
                )
            _assert_bf16_ulp_close(
                y_static,
                y_ref,
                max_ulps=0,
                label=f"CUDAGraph M={num_tokens} step={step} hit={hit_mode}",
            )
            assert float(y_static[-1].abs().max().item()) == 0.0


@_SKIP_GPU
def test_w073_fake_tensor_meta_ops() -> None:
    """Verify FakeTensor meta implementations for all W073 torch.ops.bitloom.* operators."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import ensure_escape_int6_ops_registered  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_escape_int6_ops_registered()
    with FakeTensorMode():
        x = torch.empty((24, 512), dtype=torch.bfloat16, device="cuda")
        slots = torch.empty((192,), dtype=torch.int32, device="cuda")
        s_slots = torch.empty((192,), dtype=torch.int32, device="cuda")
        hit_cnt = torch.empty((1,), dtype=torch.int32, device="cuda")

        ae, go, sp, st, mc = torch.ops.bitloom.escape_int6_moe_build_groups(
            slots, 14, None, 8, 24, hit_cnt
        )
        assert ae.shape == (14,) and go.shape == (15,)
        assert sp.shape == (192,) and st.shape == (192,) and mc.shape == (2,)

        mp = torch.empty((14, 512, 2, 32), dtype=torch.uint32, device="cuda")
        ev6 = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        ev8 = torch.empty((1024,), dtype=torch.int8, device="cuda")
        bo = torch.empty((14 * 512 * 2 + 1,), dtype=torch.uint32, device="cuda")
        rs = torch.empty((14, 512), dtype=torch.float32, device="cuda")
        isc = torch.empty((14, 512), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((192, 512), dtype=torch.bfloat16, device="cuda")

        y6 = torch.ops.bitloom.escape_int6_esc6_moe_gemm_out(
            x, slots, mp, ev6, bo, rs, out, isc, None, 8, 7, True, ae, go, sp, st, mc
        )
        assert y6.shape == (192, 512) and y6.dtype == torch.bfloat16

        y8 = torch.ops.bitloom.escape_int6_moe_gemm_out(
            x, slots, mp, ev8, bo, rs, out, isc, None, 8, True, ae, go, sp, st, mc
        )
        assert y8.shape == (192, 512) and y8.dtype == torch.bfloat16

        sw = torch.empty((2, 512, 512), dtype=torch.bfloat16, device="cuda")
        ys = torch.ops.bitloom.bf16_indexed_moe_gemm_out(
            x, s_slots, sw, out, None, 8, hit_cnt, True, None, None, None, None, None
        )
        assert ys.shape == (192, 512) and ys.dtype == torch.bfloat16

        ew = torch.empty((192,), dtype=torch.float32, device="cuda")
        yc = torch.ops.bitloom.moe_weighted_combine(out, None, ew, 8, slots, s_slots)
        assert yc.shape == (24, 512) and yc.dtype == torch.bfloat16
