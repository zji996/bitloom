"""Unit, GPU parity, degenerate route, and CUDA Graph replay tests for MoE MT2 & afp8_v2_moe.

Covers:
- Pure-Python structural checks (skipped cleanly when `packages/kernels/csrc` is absent in
  Open-Core exports):
  - `afp8_v2_moe` pass-by-value `float4` SM<89 emulation helper eliminates the 16B stack frame
    while keeping `SM89/SM90/SM120` native FP8 MMA untouched.
  - `escape_int7_v2_moe` `MAX_M_TILES=2` (`MT2`) dispatch paths across `1x4`, `2x2`, `3x1`, and
    `4x1` (with `MIN_BLOCKS=5` unscaled occupancy and `u_limit` 1-to-1 expert mapping).
- GPU bit-exactness & BF16 parity across `P in {1, 8, 24, 96, 192, 384, 768, 1024}` covering:
  - Uniform, Zipf skewed (`R_reload >= 1.5`), and degenerate routes (all tokens on 1 expert,
    all `-1` invalid slots, mixed `-1` + hot experts).
  - `W13` (`num_k_blocks >= 4`) and `W2` (`num_k_blocks <= 3`, `kb=2` and `kb=3`) shapes,
    `has_prebuilt in {False, True}`, `HAS_INPUT_SCALE in {False, True}`, and
    `skip_invalid_zero in {False, True}`.
  - `afp8_escape_int7_v2_moe_gemm` GPU parity confirming zero-frame SM<89 emulation parity.
- Full `torch.cuda.CUDAGraph` route-mutated replay:
  - Capture on cold uniform routing (`cnt <= 8`), mutate in-place to heavily skewed hot routing
    (`cnt = 20..64`), replay, mutate to all-`-1` / mixed-`-1`, replay, mutate back to cold
    routing, replay — all bit-exact (`torch.equal`) with eager execution across W13 and W2.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_kernels.jit import csrc_dir_for, csrc_escape_int6_dir  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")


# ---------------------------------------------------------------------------
# 1. Pure-Python structural checks (run in CPU `.venv` gate; Open-Core safe)
# ---------------------------------------------------------------------------


def test_afp8_v2_moe_zero_stack_guard_contract() -> None:
    afp8_dir = csrc_dir_for("afp8_prefill")
    if not afp8_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    moe_cuh = (afp8_dir / "_afp8_v2_moe_kernels.cuh").read_text(encoding="utf-8")
    moe_cu = (afp8_dir / "afp8_v2_moe_cuda.cu").read_text(encoding="utf-8")

    # SM>=89 keeps native hardware FP8 MMA; SM<89 uses pass-by-value float4 emulation (0B stack).
    assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890" in moe_cuh
    assert "afp8_v2_moe_mma_m16n8k32_e4m3_emu" in moe_cuh
    assert "static __device__ __noinline__ float4 afp8_v2_moe_mma_m16n8k32_e4m3_emu" in moe_cuh
    assert "afp8_esc7_v2_moe_grouped_kernel<1, 4, 28, 4, true, 1>" in moe_cu


def test_escape_int7_v2_moe_mt2_dispatch_contracts() -> None:
    esc_dir = csrc_escape_int6_dir()
    if not esc_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    moe_cu = (esc_dir / "escape_int7_v2_moe_cuda.cu").read_text(encoding="utf-8")
    moe_cuh = (esc_dir / "escape_int7_v2_moe_kernels.cuh").read_text(encoding="utf-8")

    # MT2 uses 1-to-1 expert mapping + L2 prefetch + Pair-2 30-bit fast path on unscaled MT<=2.
    assert "MAX_M_TILES <= 2" in moe_cuh
    assert "(MAX_M_TILES == 2)" in moe_cuh
    # All four grouped CTA geometries instantiate MT2 cleanly without debug getenv toggles.
    assert "1, 4, 28, HAS_INPUT_SCALE ? 4 : 5, HAS_INPUT_SCALE, false, 2" in moe_cu
    assert "2, 2, 28, 4, HAS_INPUT_SCALE, false, 2" in moe_cu
    assert "3, 1, 28, 4, HAS_INPUT_SCALE, false, 2" in moe_cu
    assert "4, 1, 28, 5, false, false, 2" in moe_cu
    assert "4, 1, 28, HAS_INPUT_SCALE ? 4 : 5, HAS_INPUT_SCALE, false, 2" in moe_cu
    assert "getenv" not in moe_cu


# ---------------------------------------------------------------------------
# 2. GPU helpers
# ---------------------------------------------------------------------------


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _make_mixed_mode_weights(
    e_b: int, n_rows: int, k_cols: int, *, use_is: bool, seed: int, device: object
) -> tuple[object, ...]:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_moe_for_gpu  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    num_kb = (k_cols + 255) // 256

    q = rng.integers(-7, 8, size=(e_b, n_rows, k_cols), dtype=np.int32)
    blk_modes = rng.choice([0, 1, 2], size=(e_b, n_rows, num_kb), p=[0.36, 0.60, 0.04])
    esc_mask = rng.random((e_b, n_rows, k_cols)) < 0.18
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        m_blk = np.repeat(blk_modes == mode_id, 256, axis=2)[:, :, :k_cols]
        sel = esc_mask & m_blk
        cnt = int(sel.sum())
        if cnt > 0:
            q[sel] = rng.choice(pool, size=cnt)

    q_t = torch.from_numpy(q)
    rs_2d = (torch.rand((e_b, n_rows), dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_2d = (
        (torch.rand((e_b, k_cols), dtype=torch.bfloat16, device=device) * 0.6 + 0.7).contiguous()
        if use_is
        else None
    )
    mp, ev, pb, loc, rs, is_t = pack_escape_int7_v2_moe_for_gpu(
        q_t, rs_2d, input_scale_2d=is_2d, k_group=256, device=device
    )
    w_f32 = q_t.to(device=device, dtype=torch.float32) * rs_2d.unsqueeze(2)
    return mp, ev, pb, loc, rs, is_t, w_f32


def _ref_moe_bf16(
    x: object,
    slots: object,
    tok_idx: object,
    w_f32: object,
    is_t: object | None,
) -> object:
    import torch  # noqa: PLC0415

    e_b, n_rows, _ = w_f32.shape
    p_tot = int(slots.shape[0])
    out = torch.zeros((p_tot, n_rows), dtype=torch.bfloat16, device=x.device)
    valid = (slots >= 0) & (slots < e_b) & (tok_idx >= 0) & (tok_idx < x.shape[0])
    if bool(valid.any().item()):
        v_slots = slots[valid].long()
        v_toks = tok_idx[valid].long()
        x_sel = x[v_toks]
        if is_t is not None:
            x_sel = (x_sel * is_t[v_slots]).to(torch.bfloat16)
        y_v = (
            torch.bmm(x_sel.float().unsqueeze(1), w_f32[v_slots].transpose(1, 2))
            .squeeze(1)
            .to(torch.bfloat16)
        )
        out[valid] = y_v
    return out


def _make_route(p_tot: int, e_b: int, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
    if kind == "skewed":
        w = 1.0 / np.power(np.arange(1, e_b + 1, dtype=np.float64), 1.15)
        probs = w / w.sum()
        return rng.choice(e_b, size=(p_tot,), replace=True, p=probs).astype(np.int32)
    if kind == "all_one":
        return np.full((p_tot,), e_b - 1, dtype=np.int32)
    if kind == "all_invalid":
        return np.full((p_tot,), -1, dtype=np.int32)
    if kind == "mixed_invalid_hot":
        arr = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
        arr[rng.random(p_tot) < 0.35] = -1
        hot_span = min(p_tot, 24)
        arr[:hot_span] = 0
        if p_tot >= 48:
            arr[24:40] = -1
            arr[40:48] = min(1, e_b - 1)
        return arr
    raise ValueError(f"Unknown route kind: {kind!r}")


# ---------------------------------------------------------------------------
# 3. GPU parity across P={1,8,24,96,192,384,768,1024}, W13/W2, IS on/off, prebuilt
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n_rows", "k_cols", "use_is"),
    [
        (128, 2816, True),  # W13 kb=11 with Pair-Local SINQ -> unscaled 4x1 MT2
        (128, 2048, False),  # W13 kb=8 unscaled -> unscaled 4x1 MT2
        (512, 704, False),  # W2 kb=3 large grid -> unscaled 1x4 MT2
        (512, 512, False),  # W2 kb=2 large grid -> unscaled 1x4 MT2
        (64, 704, True),  # W2 kb=3 small grid -> scaled 3x1 MT2
        (64, 512, True),  # W2 kb=2 small grid -> scaled 2x2 MT2
    ],
)
def test_mt2_parity_across_p_tiers_and_routes(n_rows: int, k_cols: int, use_is: bool) -> None:
    """Verify exact BF16 parity across all P tiers, route regimes, prebuilt, and skip_invalid."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, top_k = 16, 4
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b,
        n_rows,
        k_cols,
        use_is=use_is,
        seed=12400 + n_rows + k_cols + int(use_is),
        device=device,
    )

    for p_tot in (1, 8, 24, 96, 192, 384, 768, 1024):
        m_in = max(1, (p_tot + top_k - 1) // top_k)
        x = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) // top_k).contiguous()

        kinds = (
            ("uniform", "skewed", "all_one", "all_invalid", "mixed_invalid_hot")
            if p_tot in (192, 384, 768)
            else ("uniform", "skewed")
        )
        for k_idx, kind in enumerate(kinds):
            s_np = _make_route(p_tot, e_b, kind, seed=12450 + p_tot * 7 + k_idx)
            slots = torch.from_numpy(s_np).to(device)
            y_ref = _ref_moe_bf16(x, slots, tok_idx, w_f32, is_t)

            y_eager = ops.escape_int7_v2_moe_gemm(
                x, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=top_k
            )
            grp = ops.escape_int6_moe_build_groups(
                slots, e_b, token_indices=tok_idx, top_k=top_k, num_tokens=m_in
            )
            sentinel = torch.full((p_tot, n_rows), 5.25, dtype=torch.bfloat16, device=device)
            y_pre_zero = sentinel.clone()
            ops.escape_int7_v2_moe_gemm(
                x,
                slots,
                mp,
                ev,
                pb,
                loc,
                rs,
                input_scale=is_t,
                token_indices=tok_idx,
                top_k=top_k,
                out=y_pre_zero,
                skip_invalid_zero=False,
                prebuilt_groups=grp,
            )
            y_pre_skip = sentinel.clone()
            ops.escape_int7_v2_moe_gemm(
                x,
                slots,
                mp,
                ev,
                pb,
                loc,
                rs,
                input_scale=is_t,
                token_indices=tok_idx,
                top_k=top_k,
                out=y_pre_skip,
                skip_invalid_zero=True,
                prebuilt_groups=grp,
            )
            torch.cuda.synchronize()

            valid = slots >= 0
            if bool((~valid).any().item()):
                assert torch.all(y_eager[~valid] == 0.0)
                assert torch.all(y_pre_zero[~valid] == 0.0)
                assert torch.equal(y_pre_skip[~valid], sentinel[~valid])

            if bool(valid.any().item()):
                for tag, y in (
                    ("eager", y_eager),
                    ("prebuilt_zero", y_pre_zero),
                    ("prebuilt_skip", y_pre_skip),
                ):
                    assert _cosine_sim(y[valid], y_ref[valid]) >= 0.99998, (
                        f"{tag} cos fail N={n_rows} K={k_cols} use_is={use_is} P={p_tot} {kind}"
                    )
                    torch.testing.assert_close(
                        y[valid].float(), y_ref[valid].float(), rtol=2e-2, atol=2e-3
                    )

            if p_tot > 32:
                # Eager and prebuilt both execute the identical Grouped MT1/MT2 kernel -> bitwise!
                assert torch.equal(y_eager, y_pre_zero), (
                    f"eager != prebuilt N={n_rows} K={k_cols} use_is={use_is} P={p_tot} {kind}"
                )
                if bool(valid.any().item()):
                    assert torch.equal(y_eager[valid], y_pre_skip[valid])


@_SKIP_GPU
def test_mt2_1hot_bit_exact_identity_on_hot_experts() -> None:
    """1-hot identity probe confirming bit-exact weight decode across 16-token MT2 chunks."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, n_rows, k_cols = 8, 64, 512
    rng = np.random.default_rng(12499)
    lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    q = rng.integers(-7, 8, size=(e_b, n_rows, k_cols), dtype=np.int32)
    esc = rng.random((e_b, n_rows, k_cols)) < 0.20
    q[esc] = rng.choice(lut, size=int(esc.sum()))
    q_t = torch.from_numpy(q)
    rs_2d = torch.ones((e_b, n_rows), dtype=torch.float32, device=device)

    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_moe_for_gpu  # noqa: PLC0415

    mp, ev, pb, loc, rs, _ = pack_escape_int7_v2_moe_for_gpu(
        q_t, rs_2d, input_scale_2d=None, k_group=256, device=device
    )
    eye = torch.eye(k_cols, dtype=torch.bfloat16, device=device)
    # Route 384 tokens heavily across experts with counts 1..64 (crossing 8, 16, 24, 32 boundaries).
    p_tot = 384
    counts = [64, 33, 17, 16, 15, 9, 8, 222]
    slots_list: list[int] = []
    for e_idx, c in enumerate(counts):
        slots_list.extend([e_idx] * c)
    slots = torch.tensor(slots_list[:p_tot], dtype=torch.int32, device=device)
    tok_idx = torch.arange(p_tot, dtype=torch.int32, device=device) % k_cols

    y = ops.escape_int7_v2_moe_gemm(
        eye, slots, mp, ev, pb, loc, rs, input_scale=None, token_indices=tok_idx, top_k=1
    )
    torch.cuda.synchronize()
    q_gpu = q_t.to(device=device, dtype=torch.bfloat16)
    expected = q_gpu[slots.long(), :, tok_idx.long()]
    assert torch.equal(y, expected), "MT2 1-hot bit-exactness mismatch across count boundaries"


# ---------------------------------------------------------------------------
# 4. CUDA Graph capture on cold routing -> mutate to hot -> invalid -> cold
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n_rows", "k_cols", "use_is", "p_tot"),
    [
        (256, 2816, True, 384),  # W13 Pair-Local SINQ + unscaled 4x1 MT2
        (512, 704, False, 384),  # W2 unscaled 1x4 MT2
        (256, 2048, True, 768),  # Qwen4-like W13 at P=768
    ],
)
def test_mt2_cuda_graph_cold_hot_cold_route_mutated_replay(
    n_rows: int, k_cols: int, use_is: bool, p_tot: int
) -> None:
    """Capture graph on cold uniform routing (cnt<=8), replay on hot (cnt=20..64), -1, & cold."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, top_k = 64, 8
    m_in = p_tot // top_k
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b, n_rows, k_cols, use_is=use_is, seed=12470 + n_rows + p_tot, device=device
    )

    # Cold uniform route guaranteed cnt <= 8 on every expert (P/E_b = 6 for 384; mask tail for 768).
    cold_np = np.arange(p_tot, dtype=np.int32) % e_b
    if p_tot > e_b * 8:
        cold_np[e_b * 6 :] = -1
    x_static = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    slots_static = torch.from_numpy(cold_np).to(device).contiguous()
    out_static = torch.empty((p_tot, n_rows), dtype=torch.bfloat16, device=device)
    tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) // top_k).contiguous()

    def _run_step() -> None:
        grp = ops.escape_int6_moe_build_groups(slots_static, e_b, top_k=top_k, num_tokens=m_in)
        ops.escape_int7_v2_moe_gemm(
            x_static,
            slots_static,
            mp,
            ev,
            pb,
            loc,
            rs,
            input_scale=is_t,
            top_k=top_k,
            out=out_static,
            skip_invalid_zero=False,
            prebuilt_groups=grp,
        )

    for _ in range(3):
        _run_step()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_step()

    rng = np.random.default_rng(12480 + p_tot)
    hot_np = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
    hot_np[:64] = 0
    hot_np[64:104] = 1
    hot_np[104:128] = 2
    hot_np[128:156] = -1

    all_inv_np = np.full((p_tot,), -1, dtype=np.int32)
    cold2_np = ((np.arange(p_tot, dtype=np.int32) + 7) % e_b).astype(np.int32)
    if p_tot > e_b * 8:
        cold2_np[e_b * 5 :] = -1

    for label, r_np in (
        ("hot_skew_cnt64", hot_np),
        ("all_invalid", all_inv_np),
        ("back_to_cold", cold2_np),
    ):
        new_x = (
            torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        x_static.copy_(new_x)
        slots_static.copy_(torch.from_numpy(r_np).to(device))
        out_static.fill_(2.5)

        graph.replay()
        torch.cuda.synchronize()
        y_graph = out_static.clone()

        out_eager = torch.full((p_tot, n_rows), 2.5, dtype=torch.bfloat16, device=device)
        grp_e = ops.escape_int6_moe_build_groups(slots_static, e_b, top_k=top_k, num_tokens=m_in)
        ops.escape_int7_v2_moe_gemm(
            x_static,
            slots_static,
            mp,
            ev,
            pb,
            loc,
            rs,
            input_scale=is_t,
            top_k=top_k,
            out=out_eager,
            skip_invalid_zero=False,
            prebuilt_groups=grp_e,
        )
        torch.cuda.synchronize()
        assert torch.equal(y_graph, out_eager), f"CUDAGraph replay != eager on {label}"

        y_ref = _ref_moe_bf16(x_static, slots_static, tok_idx, w_f32, is_t)
        assert _cosine_sim(y_graph, y_ref) >= 0.99998, f"CUDAGraph ref cos fail on {label}"
        torch.testing.assert_close(y_graph.float(), y_ref.float(), rtol=2e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 5. GPU afp8_v2_moe parity (verifies zero-frame SM<89 emulation stays intact)
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_afp8_v2_moe_zero_stack_emulation_gpu_parity() -> None:
    """Verify afp8_escape_int7_v2_moe_gemm remains numerically accurate after 0B-stack fix."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415
    from bitloom_kernels.afp8 import (  # noqa: PLC0415
        afp8_escape_int7_v2_moe_gemm,
        ensure_afp8_prefill_ops_registered,
    )

    ensure_afp8_prefill_ops_registered()
    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")

    e_b, n_rows, k_cols, top_k, p_tot = 8, 128, 704, 4, 64
    m_in = p_tot // top_k
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b, n_rows, k_cols, use_is=True, seed=12491, device=device
    )
    x = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    s_np = _make_route(p_tot, e_b, "mixed_invalid_hot", seed=12492)
    slots = torch.from_numpy(s_np).to(device)
    tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) // top_k).contiguous()
    grp = ops.escape_int6_moe_build_groups(slots, e_b, top_k=top_k, num_tokens=m_in)

    y_afp8 = afp8_escape_int7_v2_moe_gemm(
        x, slots, mp, ev, pb, loc, rs, input_scale=is_t, top_k=top_k, prebuilt_groups=grp
    )
    torch.cuda.synchronize()
    y_ref = _ref_moe_bf16(x, slots, tok_idx, w_f32, is_t)
    valid = slots >= 0
    assert torch.all(y_afp8[~valid] == 0.0)
    assert _cosine_sim(y_afp8[valid], y_ref[valid]) >= 0.9985
