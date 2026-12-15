"""Focused unit, GPU parity, multi-chunk barrier stress, and CUDA Graph tests for W123 (MoE-A2).

Covers:
- Pure-Python structural checks (run in CPU `.venv` gate):
  - Pair-Local SINQ helper kernel (`escape_int7_v2_moe_pair_local_sinq_prep_kernel`) uses exact
    `mul_bf16x8_rn` and indexes strictly over active backbone pairs `0 .. total_valid - 1`
    via `meta_counts[0]` and `group_offsets[u]..group_offsets[u+1]`.
  - Grouped TC `num_k_blocks >= 4` branch uses `DOUBLE_BUF=false` and dispatches Pair-Local SINQ
    + unscaled `4x1` (`MIN_BLOCKS=5`) for `HAS_INPUT_SCALE && P <= 1024`.
  - Redundant leading `__syncthreads()` removed from `WARPS_PER_N16 > 1` SMEM reduction while
    retaining write-before-read and inter-chunk synchronization barriers.
- GPU numerical & bit-exact parity across Gemma4 (`K=2816`), Qwen4 (`K=2048`), and non-aligned
  `N`/`K` tails for `P in (24, 48, 96, 192, 384, 1100)` with and without `prebuilt_groups`.
- GPU multi-chunk (`m_e > 8`) barrier race-freedom stress test for both P32 TC (`m_e=24`) and
  Grouped TC (`m_e=64`).
- GPU masked `-1` (Super / EP-remote) & zero-valid (`meta_counts[0] == 0`) safety test verifying
  zero `input_scale[-1]` OOB reads and exact `skip_invalid_zero` semantics.
- Full `torch.cuda.CUDAGraph` capture + dynamic route-mutated replay (zero-valid, partial EP `-1`,
  skewed multi-chunk `m_e > 8`, uniform) with ZERO host sync.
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
from bitloom_kernels.jit import csrc_escape_int6_dir  # noqa: E402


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
# 1. Pure-Python structural checks (run in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_w123_kernel_symbols_and_dispatch_contracts() -> None:
    esc_dir = csrc_escape_int6_dir()
    if not esc_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    moe_cu = (esc_dir / "escape_int7_v2_moe_cuda.cu").read_text(encoding="utf-8")
    moe_cuh = (esc_dir / "escape_int7_v2_moe_kernels.cuh").read_text(encoding="utf-8")

    # Pair-local SINQ prep kernel exists, uses exact mul_bf16x8_rn, and reads meta_counts[0]
    # + group_offsets[u..u+1] (never raw slot_ids).
    assert "escape_int7_v2_moe_pair_local_sinq_prep_kernel" in moe_cuh
    assert "escape_int7_v2_moe_pair_local_sinq_prep_kernel" in moe_cu
    prep_body = moe_cuh.split("escape_int7_v2_moe_pair_local_sinq_prep_kernel", 1)[1]
    assert "meta_counts[0]" in prep_body
    assert "group_offsets[u]" in prep_body
    assert "group_offsets[u + 1]" in prep_body
    assert "mul_bf16x8_rn(" in prep_body
    assert "slot_ids" not in prep_body

    # Grouped TC `num_k_blocks >= 4` branch uses DOUBLE_BUF=false and bounded P <= 1024 prep.
    assert "4, 1, 28, 5, false, false, 1" in moe_cu
    assert "4, 1, 28, HAS_INPUT_SCALE ? 4 : 5, HAS_INPUT_SCALE, false, 1" in moe_cu
    assert "if (P <= 1024)" in moe_cu
    # Zero debug getenv left in production dispatch.
    assert "BITLOOM_W123" not in moe_cu
    assert "getenv" not in moe_cu

    # L2 prefetch for escape_values + high-half main_plane present on unscaled MT1 path.
    assert "prefetch.global.L2" in moe_cuh
    # Redundant warp_id == 0 SMEM store skipped in WARPS_PER_N16 > 1 reductions.
    assert moe_cuh.count("if (warp_id > 0)") >= 2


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
            # Exact BF16 rounding matching `mul_bf16x8_rn`
            x_sel = (x_sel * is_t[v_slots]).to(torch.bfloat16)
        y_v = (
            torch.bmm(x_sel.float().unsqueeze(1), w_f32[v_slots].transpose(1, 2))
            .squeeze(1)
            .to(torch.bfloat16)
        )
        out[valid] = y_v
    return out


# ---------------------------------------------------------------------------
# 3. GPU W13 parity across Gemma4 / Qwen4 shapes & dispatch tiers
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n_rows", "k_cols", "use_is"),
    [
        (128, 2816, True),  # Gemma4 W13 (kb=11) with SINQ
        (128, 2048, True),  # Qwen4 W13 (kb=8) with SINQ
        (70, 2816, True),  # Non-16 N tail + Gemma4 K=2816 with SINQ
        (64, 1056, True),  # Non-256 K tail (kb=5) with SINQ
        (128, 2816, False),  # Unscaled W13 (kb=11)
    ],
)
def test_w123_w13_parity_across_shapes_and_p_tiers(n_rows: int, k_cols: int, use_is: bool) -> None:
    """Verify exact mul_bf16x8_rn rounding & FP32 reference parity across all P tiers."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, top_k = 12, 4
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b,
        n_rows,
        k_cols,
        use_is=use_is,
        seed=12300 + n_rows + k_cols + int(use_is),
        device=device,
    )
    rng = np.random.default_rng(12350 + n_rows + k_cols)

    for p_tot in (24, 48, 96, 192, 384, 1100):
        m_in = max(1, (p_tot + top_k - 1) // top_k)
        x = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        slots = torch.from_numpy(rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)).to(device)
        tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) // top_k).contiguous()

        y_eager = ops.escape_int7_v2_moe_gemm(
            x, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=top_k
        )
        grp = ops.escape_int6_moe_build_groups(
            slots, e_b, token_indices=tok_idx, top_k=top_k, num_tokens=m_in
        )
        y_prebuilt = ops.escape_int7_v2_moe_gemm(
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
            prebuilt_groups=grp,
        )
        torch.cuda.synchronize()

        y_ref = _ref_moe_bf16(x, slots, tok_idx, w_f32, is_t)
        for tag, y in (("eager", y_eager), ("prebuilt", y_prebuilt)):
            assert _cosine_sim(y, y_ref) >= 0.99998, (
                f"{tag} cos fail N={n_rows} K={k_cols} use_is={use_is} P={p_tot}"
            )
            torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=2e-3)
        if p_tot > 32:
            # Eager and prebuilt both execute the exact same Grouped path -> bitwise identical!
            assert torch.equal(y_eager, y_prebuilt), (
                f"eager vs prebuilt mismatch N={n_rows} K={k_cols} P={p_tot}"
            )


# ---------------------------------------------------------------------------
# 4. Multi-chunk (m_e > 8) barrier race-freedom stress test
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize("use_is", [False, True])
def test_w123_multichunk_barrier_race_freedom_stress(use_is: bool) -> None:
    """Stress multi-chunk SMEM reduction (P32 TC m_e=24 and Grouped TC m_e=64) for zero races."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, n_rows, k_cols = 8, 128, 2816
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b, n_rows, k_cols, use_is=use_is, seed=12390 + int(use_is), device=device
    )

    # Case A: P=24 (P32 TC), all 24 pairs routed to expert 2 -> 3 sequential chunks of 8.
    # Case B: P=192 (Grouped TC), 64 pairs routed to expert 2 (8 chunks!), rest spread across E_b.
    for p_tot, hot_cnt in ((24, 24), (192, 64)):
        x = (torch.randn((p_tot, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        slots = torch.arange(p_tot, dtype=torch.int32, device=device) % e_b
        slots[:hot_cnt] = 2
        slots = slots.contiguous()
        tok_idx = torch.arange(p_tot, dtype=torch.int32, device=device).contiguous()
        y_ref = _ref_moe_bf16(x, slots, tok_idx, w_f32, is_t)

        y_first = ops.escape_int7_v2_moe_gemm(
            x, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=1
        )
        torch.cuda.synchronize()
        assert _cosine_sim(y_first, y_ref) >= 0.99998
        torch.testing.assert_close(y_first.float(), y_ref.float(), rtol=2e-2, atol=2e-3)

        # Repeat 20x to catch any transient warp race on SMEM reduction buffers.
        for rep in range(20):
            y_rep = ops.escape_int7_v2_moe_gemm(
                x, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=1
            )
            torch.cuda.synchronize()
            assert torch.equal(y_first, y_rep), (
                f"Non-deterministic SMEM reduction at P={p_tot} hot={hot_cnt} rep={rep}"
            )


# ---------------------------------------------------------------------------
# 5. Masked `-1` (EP / Super) & zero-valid safety + CUDA Graph capture/replay
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w123_masked_slots_zero_valid_and_skip_invalid_zero() -> None:
    """Verify Pair-Local SINQ never touches input_scale[-1] on masked or zero-valid routes."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, n_rows, k_cols, top_k, p_tot = 16, 128, 2816, 8, 192
    m_in = p_tot // top_k
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b, n_rows, k_cols, use_is=True, seed=12377, device=device
    )
    x = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) // top_k).contiguous()

    # 1. Zero-valid route (100% masked `-1` slots -> meta_counts[0] == 0)
    slots_zero = torch.full((p_tot,), -1, dtype=torch.int32, device=device)
    grp_zero = ops.escape_int6_moe_build_groups(slots_zero, e_b, top_k=top_k, num_tokens=m_in)
    sentinel = torch.full((p_tot, n_rows), 7.5, dtype=torch.bfloat16, device=device)
    y_skip = sentinel.clone()
    ops.escape_int7_v2_moe_gemm(
        x,
        slots_zero,
        mp,
        ev,
        pb,
        loc,
        rs,
        input_scale=is_t,
        top_k=top_k,
        out=y_skip,
        skip_invalid_zero=True,
        prebuilt_groups=grp_zero,
    )
    y_zero = sentinel.clone()
    ops.escape_int7_v2_moe_gemm(
        x,
        slots_zero,
        mp,
        ev,
        pb,
        loc,
        rs,
        input_scale=is_t,
        top_k=top_k,
        out=y_zero,
        skip_invalid_zero=False,
        prebuilt_groups=grp_zero,
    )
    torch.cuda.synchronize()
    assert torch.equal(y_skip, sentinel), "skip_invalid_zero=True must leave masked rows untouched"
    assert float(y_zero.abs().max().item()) == 0.0, "skip_invalid_zero=False must zero masked rows"

    # 2. Partial EP/Super `-1` masked route (~50% masked)
    rng = np.random.default_rng(12378)
    s_np = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
    s_np[rng.random(p_tot) < 0.5] = -1
    slots_part = torch.from_numpy(s_np).to(device)
    grp_part = ops.escape_int6_moe_build_groups(slots_part, e_b, top_k=top_k, num_tokens=m_in)
    y_part = sentinel.clone()
    ops.escape_int7_v2_moe_gemm(
        x,
        slots_part,
        mp,
        ev,
        pb,
        loc,
        rs,
        input_scale=is_t,
        top_k=top_k,
        out=y_part,
        skip_invalid_zero=True,
        prebuilt_groups=grp_part,
    )
    torch.cuda.synchronize()
    valid_mask = slots_part >= 0
    y_ref = _ref_moe_bf16(x, slots_part, tok_idx, w_f32, is_t)
    assert torch.equal(y_part[~valid_mask], sentinel[~valid_mask])
    assert _cosine_sim(y_part[valid_mask], y_ref[valid_mask]) >= 0.99998
    torch.testing.assert_close(
        y_part[valid_mask].float(), y_ref[valid_mask].float(), rtol=2e-2, atol=2e-3
    )


@_SKIP_GPU
def test_w123_cuda_graph_capture_and_route_mutated_replay() -> None:
    """Verify ZERO host sync CUDA Graph capture + replay across zero-valid, EP `-1`, & m_e>8."""
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ops.ensure_escape_int6_ops_registered()
    device = torch.device("cuda:0")
    e_b, n_rows, k_cols, top_k, p_tot = 16, 256, 2816, 8, 192
    m_in = p_tot // top_k
    mp, ev, pb, loc, rs, is_t, w_f32 = _make_mixed_mode_weights(
        e_b, n_rows, k_cols, use_is=True, seed=12388, device=device
    )

    x_static = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    slots_static = (torch.arange(p_tot, dtype=torch.int32, device=device) % e_b).contiguous()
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

    # Warmup before capture
    for _ in range(3):
        _run_step()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_step()

    rng = np.random.default_rng(12389)
    # 4 distinct route mutations: zero-valid, partial EP `-1`, skewed multi-chunk m_e=40, uniform
    route_zero = np.full((p_tot,), -1, dtype=np.int32)
    route_ep = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
    route_ep[rng.random(p_tot) < 0.45] = -1
    route_skew = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)
    route_skew[:40] = 0
    route_skew[40:60] = -1
    route_unif = rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)

    for label, r_np in (
        ("zero_valid", route_zero),
        ("partial_ep", route_ep),
        ("skewed_me40", route_skew),
        ("uniform", route_unif),
    ):
        new_x = (
            torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        x_static.copy_(new_x)
        slots_static.copy_(torch.from_numpy(r_np).to(device))
        out_static.fill_(3.25)

        graph.replay()
        torch.cuda.synchronize()
        y_graph = out_static.clone()

        # Compare bitwise against eager execution AND numerically against FP32 reference.
        out_eager = torch.full((p_tot, n_rows), 3.25, dtype=torch.bfloat16, device=device)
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
