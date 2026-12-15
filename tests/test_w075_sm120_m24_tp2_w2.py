"""Unit & CUDA numerical regression tests for W075:
- Task 1: `sm_86`/`sm_89`/`sm_120` 0-spill `decode_escape_int6_cp16_2row_kernel` (`TM=2/3` 8-reg
  per-word live-range reduction) & small-M Dense (`M=1..4`) parity.
- Task 2: SM120 `M=17..24` SM-proportional wide-prefill crossover (`((N+63)/64)*4 >= 3*sm_count`)
  and balanced `>= 3 K-blocks/split` Split-K model eliminating the `N=4080 -> 4096` cliff.
- Task 3: `TP=2` MoE `w2` `K=352` (`num_k_blocks <= 2`) `1 warp/N16 x 4 N16/CTA` single-warp
  no-reduction fast path across `p32` (`8 < P <= 32`) and `grouped` (`P > 32`).
- Task 4: `review-w066` Format v2 `escape_int7_v2` security hardening (`mode == 3` branchless clamp
  to `2u`, `!fast_k256` 4-byte `escape_values` alignment clone, `numel >= 4` & 32-bit bound checks).

Runs pure-Python invariants in CPU-only `.venv` (and stripped Open-Core trees without `csrc/`), and
executes full GPU verification when PyTorch + SM>=80 CUDA GPU are available.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct script execution without pytest
    pytest = None  # type: ignore[assignment]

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
_SKIP_GPU = (
    pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")
    if pytest is not None
    else (lambda fn: fn)
)


# ---------------------------------------------------------------------------
# Reference dispatch model mirrors for pure-Python verification
# ---------------------------------------------------------------------------


def _choose_m17_24_path_and_split_k(
    m: int, n: int, k: int, sm_count: int, *, high_er: bool = False
) -> tuple[str, int, int, int]:
    """Mirror `dispatch_escape_int6_esc6_gemm` for `17 <= M <= 24` (`fast_k256`).

    Returns `(path, split_k, total_ctas, workspace_bytes)`.
    """
    assert 17 <= m <= 24
    num_kb = (k + 255) // 256
    high_sm = sm_count >= 128
    prefill_base_ctas = ((n + 63) // 64) * ((m + 31) // 32)
    use_prefill = high_sm and (not high_er) and (prefill_base_ctas * 4 >= 3 * sm_count)

    if not use_prefill:
        base_ctas = (n + 15) // 16
        if high_er:
            sk = 1
        elif base_ctas <= sm_count and num_kb >= 16:
            sk = 4
        elif base_ctas < 2 * sm_count and num_kb >= 8:
            sk = 2
        else:
            sk = 1
        total_ctas = base_ctas * ((m + 23) // 24) * sk
        ws_bytes = 0 if sk == 1 else (sk * m * n * 4)
        return ("tc_smallm_24x16", sk, total_ctas, ws_bytes)

    if high_er:
        sk = 1
    elif prefill_base_ctas <= sm_count:
        if num_kb >= 12:
            sk = 4
        elif num_kb >= 9:
            sk = 3
        elif num_kb >= 6:
            sk = 2
        else:
            sk = 1
    elif prefill_base_ctas <= 2 * sm_count and num_kb >= 6:
        sk = 2
    else:
        sk = 1
    total_ctas = prefill_base_ctas * sk
    ws_bytes = 0 if sk == 1 else (sk * m * n * 4)
    return ("prefill_32x64", sk, total_ctas, ws_bytes)


# ---------------------------------------------------------------------------
# Pure-Python checks (always executed in CPU `.venv` and Open-Core export)
# ---------------------------------------------------------------------------


def test_w075_csrc_invariants_when_present() -> None:
    esc_dir = csrc_escape_int6_dir()
    if not esc_dir.is_dir():
        assert not esc_dir.exists()
        return

    kernels_cuh = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(esc_dir.glob("*.cuh"))
        if p.name == "escape_int6_kernels.cuh" or p.name.startswith("_v1_")
    )
    v2_cuh = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(esc_dir.glob("*.cuh"))
        if p.name == "escape_int7_v2_kernels.cuh" or p.name.startswith("_v2_")
    )
    cuda_cu = "\n".join(p.read_text(encoding="utf-8") for p in sorted(esc_dir.glob("*.cu")))

    # Task 1: Single-word 8-reg decode-accumulate in cp16_2row TM=2/3 + SM100+ 0-spill bounds
    assert "proc_word6" in kernels_cuh
    assert "BITLOOM_MOE_CP16_MIN_BLOCKS" in kernels_cuh

    # Task 2: Hardcoded `N >= 4096` cliff removed, replaced by SM-proportional gate + >=3 kb/split
    assert "!(high_sm && !high_er && N >= 4096)" not in cuda_cu
    assert "((N + 63) / 64) * 4 >= 3 * sm_count" in cuda_cu
    assert "if (num_k_blocks >= 12) split_k = 4;" in cuda_cu
    assert "else if (num_k_blocks >= 9) split_k = 3;" in cuda_cu

    # Task 3: Single-warp no-reduction `<1, 4, 28, 4, ...>` for `num_k_blocks <= 2` in p32 & grouped
    assert "num_k_blocks <= 2 && ((N + 63) / 64) * P >= 2 * current_device_sm_count()" in cuda_cu
    assert "num_k_blocks <= 2 && ((N + 63) / 64) * grid_y_grp >= 2 * sm_count" in cuda_cu

    # Task 4: review-w066 Major-4 (`mode == 3` clamp to `2u`) + Major-2/Minor-1,3 host checks
    assert "mode = (rmode > 2u) ? 2u : rmode;" in v2_cuh
    assert "esc_numel64 >= 4 && (esc_numel64 & 3) == 0" in cuda_cu
    assert "(reinterpret_cast<uintptr_t>(esc_c.data_ptr()) & 0x3u) != 0u" in cuda_cu


def test_w075_sm120_m24_dispatch_and_splitk_model_cpu() -> None:
    # 1. On 170-SM SM120 at M=24, K=2816 (11 K-blocks): N=4080 -> 4096 -> 4224 has zero cliff
    p_4080, sk_4080, cta_4080, ws_4080 = _choose_m17_24_path_and_split_k(24, 4080, 2816, 170)
    p_4096, sk_4096, cta_4096, ws_4096 = _choose_m17_24_path_and_split_k(24, 4096, 2816, 170)
    p_4224, sk_4224, cta_4224, ws_4224 = _choose_m17_24_path_and_split_k(24, 4224, 2816, 170)

    assert p_4080 == p_4096 == p_4224 == "tc_smallm_24x16"
    assert sk_4080 == sk_4096 == sk_4224 == 2
    assert (cta_4080, cta_4096, cta_4224) == (510, 512, 528)
    assert ws_4096 == 2 * 24 * 4096 * 4  # 768 KiB (down 50% from old 1.5 MiB)
    assert ws_4224 == 2 * 24 * 4224 * 4  # 792 KiB (Gemma 4 shared_gu)
    assert math.isclose(ws_4096 / ws_4080, 4096.0 / 4080.0, rel_tol=1e-6)

    # 2. Wide Gemma 4 QKV projections (N=8192 / 9216, K=2816, kb=11) on 170-SM SM120 use
    #    Prefill TC (32x64) with balanced SK=3 (splits of 3, 4, 4 K-blocks; -25% workspace vs SK=4)
    p_8192, sk_8192, cta_8192, ws_8192 = _choose_m17_24_path_and_split_k(24, 8192, 2816, 170)
    assert (p_8192, sk_8192, cta_8192) == ("prefill_32x64", 3, 384)
    assert ws_8192 == 3 * 24 * 8192 * 4  # 2.25 MiB vs old 3.0 MiB

    #    When K=4096 (kb=16 >= 12), SK=4 yields exact uniform 4, 4, 4, 4 K-blocks/split
    p_8k4k, sk_8k4k, cta_8k4k, _ = _choose_m17_24_path_and_split_k(24, 8192, 4096, 170)
    assert (p_8k4k, sk_8k4k, cta_8k4k) == ("prefill_32x64", 4, 512)

    # 3. 68-SM SM86 keeps 100% of M=17..24 on Zero-Transpose TC small-M across all N
    for n_test in (1664, 2816, 4096, 4224, 8192, 14336):
        path_sm86, _, _, _ = _choose_m17_24_path_and_split_k(24, n_test, 2816, 68)
        assert path_sm86 == "tc_smallm_24x16"

    # 4. Exhaustive per-split K-block floor invariant: whenever SK > 1, every split has >= 3 kb
    for sm in (68, 80, 128, 142, 170):
        for num_kb in range(1, 33):
            k = num_kb * 256
            for n in (1024, 2816, 4080, 4096, 4224, 6144, 8192, 14336):
                _, sk, _, _ = _choose_m17_24_path_and_split_k(24, n, k, sm)
                if sk > 1:
                    for sk_id in range(sk):
                        kb_begin = (num_kb * sk_id) // sk
                        kb_end = (num_kb * (sk_id + 1)) // sk
                        assert kb_end - kb_begin >= 3, (
                            f"Runt split {kb_end - kb_begin} < 3 "
                            f"on sm={sm} N={n} kb={num_kb} sk={sk}"
                        )


# ---------------------------------------------------------------------------
# GPU helpers & numerical parity tests
# ---------------------------------------------------------------------------


def _assert_bf16_close_to_fp32_ref(y_bf16: object, ref_f32: object, *, label: str = "") -> None:
    import torch  # noqa: PLC0415

    assert not torch.isnan(y_bf16).any(), f"[{label}] NaN detected in output"
    ref_bf16 = ref_f32.to(torch.bfloat16)
    y_f32 = y_bf16.to(torch.float32)
    ref_bf16_f32 = ref_bf16.to(torch.float32)

    y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
    r_bits = ref_bf16.contiguous().view(torch.int16).to(torch.int32)
    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)
    ulp_diff = (y_ord - r_ord).abs()

    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    significant = ref_f32.abs() > (1e-3 * rms)
    max_ulp = int(ulp_diff[significant].max().item()) if bool(significant.any().item()) else 0
    rel_l2 = float((y_f32 - ref_f32).norm().item() / (ref_f32.norm().item() + 1e-8))
    max_abs = float((y_f32 - ref_bf16_f32).abs().max().item())

    assert rel_l2 < 6e-3, f"[{label}] rel_l2={rel_l2:.6f}, max_abs={max_abs:.6f}, max_ulp={max_ulp}"
    assert max_ulp <= 2, f"[{label}] max_ulp={max_ulp} > 2 (rel_l2={rel_l2:.6f})"


def _sample_lut7_matrix(rows: int, cols: int, *, er: float, seed: int) -> object:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    q = rng.integers(-7, 8, size=(rows, cols), dtype=np.int32)
    if er > 0.0:
        lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
        mask = rng.random((rows, cols), dtype=np.float32) < er
        n_esc = int(mask.sum())
        if n_esc > 0:
            q[mask] = rng.choice(lut, size=n_esc)
    return torch.from_numpy(q)


@_SKIP_GPU
def test_w075_dense_small_m_and_m17_24_numerical_and_cudagraph() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: E402, PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: E402, PLC0415

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(20260751)

    shapes = [
        # (N, K, er, use_is)
        (2816, 2816, 0.18, True),
        (4080, 2816, 0.18, True),
        (4096, 2816, 0.18, True),
        (4224, 2816, 0.18, True),
        (2816, 4096, 0.18, True),
        (512, 4352, 0.18, False),  # kb=17 DOUBLE_BUF=true without SINQ input_scale
        (512, 2816, 0.0, True),  # 0% ER ZERO_ESC path
        (512, 2816, 0.40, False),  # high_er stride=56 path without SINQ input_scale
    ]

    for idx, (n, k, er, use_is) in enumerate(shapes):
        q = _sample_lut7_matrix(n, k, er=er, seed=7500 + idx).to(device=device, dtype=torch.int16)
        rs = (
            torch.rand((n,), generator=gen, device=device, dtype=torch.float32) * 0.03 + 0.005
        ).contiguous()
        ins = (
            (
                torch.rand((k,), generator=gen, device=device, dtype=torch.bfloat16) * 0.5 + 0.75
            ).contiguous()
            if use_is
            else None
        )
        w = pack_escape_int6_for_gpu(
            q, rs, logical_bits=7, k_group=256, input_scale=ins, escape_value_bits=6
        )
        w_f32 = q.float() * rs.unsqueeze(1)

        batch_sizes = (1, 2, 3, 4, 16, 17, 24, 32) if n <= 2816 else (2, 3, 17, 24)
        for m in batch_sizes:
            x = (
                torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
            ).contiguous()
            x_eff = (x * ins).float() if ins is not None else x.float()
            ref_f32 = x_eff @ w_f32.T
            y = escape_int6_gemm(x, w)
            _assert_bf16_close_to_fp32_ref(y, ref_f32, label=f"dense_{n}x{k}_er{er}_M{m}")

            if m in (3, 24) and n == 2816 and k == 2816 and use_is and er > 0:
                g = torch.cuda.CUDAGraph()
                x_static = x.clone()
                _ = escape_int6_gemm(x_static, w)
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    y_graph = escape_int6_gemm(x_static, w)
                x_new = (
                    torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
                ).contiguous()
                x_static.copy_(x_new)
                g.replay()
                torch.cuda.synchronize()
                y_eager = escape_int6_gemm(x_new, w)
                assert torch.equal(y_graph, y_eager)


@_SKIP_GPU
def test_w075_tp2_moe_w2_k352_single_warp_parity_and_cudagraph() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: E402, PLC0415
    from bitloom_kernels.ops import escape_int6_esc6_moe_gemm  # noqa: E402, PLC0415

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(20260753)
    rng = np.random.default_rng(753)

    # Test TP=2 w2 K=352 (kb=2) across wide N=2816 (1w x 4N16 fast path), odd-tail N=2824,
    # narrow N=48 (2w x 2N16 fallback when CTAs < 2*sm_count), K=256 (kb=1), and K=512 (kb=2).
    configs = [
        (32, 2816, 352, (8, 24, 32, 48, 192, 384)),
        (16, 2824, 352, (24, 64)),  # non-multiple-of-64 N tail boundary
        (16, 48, 352, (16, 48)),  # small-grid fallback (< 2 * sm_count CTAs)
        (16, 2816, 256, (24, 64)),  # kb=1 single-warp fast path
        (16, 2816, 512, (24, 64)),  # kb=2 full 512-col Hi-Half active
        (16, 512, 352, (1088,)),  # P > 1024 MAX_M_TILES=4 fast path
    ]

    for cfg_idx, (e_b, n_w2, k_w2, p_list) in enumerate(configs):
        q_all = _sample_lut7_matrix(e_b * n_w2, k_w2, er=0.18, seed=8500 + cfg_idx).to(
            device=device, dtype=torch.int16
        )
        rs_flat = (
            torch.rand((e_b * n_w2,), generator=gen, device=device, dtype=torch.float32) * 0.03
            + 0.005
        ).contiguous()
        w_flat = pack_escape_int6_for_gpu(
            q_all, rs_flat, logical_bits=7, k_group=256, escape_value_bits=6
        )
        num_kb = (k_w2 + 255) // 256
        mp = w_flat.main_plane.view(e_b, n_w2, num_kb, 32).contiguous()
        ev = w_flat.escape_values.contiguous()
        bo = w_flat.block_escape_offsets.contiguous()
        rs = w_flat.row_scale.view(e_b, n_w2).contiguous()
        ins = (
            torch.rand((e_b, k_w2), generator=gen, device=device, dtype=torch.bfloat16) * 0.5 + 0.75
        ).contiguous()
        w_f32 = q_all.view(e_b, n_w2, k_w2).float() * rs.unsqueeze(2)

        for p in p_list:
            slots_np = rng.integers(0, e_b, size=(p,), dtype=np.int32)
            slots_np[rng.random(p) < 0.1] = -1  # 10% masked Super/non-local slots
            slots = torch.from_numpy(slots_np).to(device=device, dtype=torch.int32).contiguous()
            x = (
                torch.randn((p, k_w2), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
            ).contiguous()

            y = escape_int6_esc6_moe_gemm(
                x, slots, mp, ev, bo, rs, input_scale=ins, top_k=1, logical_bits=7
            )
            y_no_is = escape_int6_esc6_moe_gemm(
                x, slots, mp, ev, bo, rs, input_scale=None, top_k=1, logical_bits=7
            )

            # Vectorized FP32 reference check across all P pairs
            valid_mask = slots >= 0
            safe_slots = torch.where(valid_mask, slots, torch.zeros_like(slots)).long()
            x_scaled = (x * ins[safe_slots]).float()
            ref_f32 = torch.bmm(x_scaled.unsqueeze(1), w_f32[safe_slots].transpose(1, 2)).squeeze(1)
            ref_f32 = torch.where(valid_mask.unsqueeze(1), ref_f32, torch.zeros_like(ref_f32))
            _assert_bf16_close_to_fp32_ref(
                y, ref_f32, label=f"moe_w2_E{e_b}_N{n_w2}_K{k_w2}_P{p}_is"
            )

            ref_no_is = torch.bmm(
                x.float().unsqueeze(1), w_f32[safe_slots].transpose(1, 2)
            ).squeeze(1)
            ref_no_is = torch.where(valid_mask.unsqueeze(1), ref_no_is, torch.zeros_like(ref_no_is))
            _assert_bf16_close_to_fp32_ref(
                y_no_is, ref_no_is, label=f"moe_w2_E{e_b}_N{n_w2}_K{k_w2}_P{p}_nois"
            )

            if bool((~valid_mask).any().item()):
                assert torch.all(y[~valid_mask] == 0)
                assert torch.all(y_no_is[~valid_mask] == 0)

            # Verify explicit token_indices, prebuilt groups, and CUDA Graph replay on TP=2 shapes
            if e_b == 32 and n_w2 == 2816 and k_w2 == 352 and p in (24, 192):
                tok_idx = torch.from_numpy(rng.permutation(p).astype(np.int32)).to(device=device)
                y_tok = escape_int6_esc6_moe_gemm(
                    x,
                    slots,
                    mp,
                    ev,
                    bo,
                    rs,
                    input_scale=ins,
                    token_indices=tok_idx,
                    top_k=1,
                    logical_bits=7,
                )
                x_perm_scaled = (x[tok_idx.long()] * ins[safe_slots]).float()
                ref_tok = torch.bmm(
                    x_perm_scaled.unsqueeze(1), w_f32[safe_slots].transpose(1, 2)
                ).squeeze(1)
                ref_tok = torch.where(valid_mask.unsqueeze(1), ref_tok, torch.zeros_like(ref_tok))
                _assert_bf16_close_to_fp32_ref(y_tok, ref_tok, label=f"moe_w2_tok_idx_P{p}")

                if p > 32:
                    ae, go, sp, st, mc = torch.ops.bitloom.escape_int6_moe_build_groups(
                        slots, e_b, None, 1, p, None
                    )
                    out_pre = torch.zeros_like(y)
                    torch.ops.bitloom.escape_int6_esc6_moe_gemm_out(
                        x, slots, mp, ev, bo, rs, out_pre, ins, None, 1, 7, True, ae, go, sp, st, mc
                    )
                    assert torch.equal(out_pre, y)

                g = torch.cuda.CUDAGraph()
                x_static = x.clone()
                _ = escape_int6_esc6_moe_gemm(
                    x_static, slots, mp, ev, bo, rs, input_scale=ins, top_k=1, logical_bits=7
                )
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    y_g = escape_int6_esc6_moe_gemm(
                        x_static, slots, mp, ev, bo, rs, input_scale=ins, top_k=1, logical_bits=7
                    )
                x_next = (
                    torch.randn((p, k_w2), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
                ).contiguous()
                x_static.copy_(x_next)
                g.replay()
                torch.cuda.synchronize()
                y_e = escape_int6_esc6_moe_gemm(
                    x_next, slots, mp, ev, bo, rs, input_scale=ins, top_k=1, logical_bits=7
                )
                assert torch.equal(y_g, y_e)


@_SKIP_GPU
def test_w075_format_v2_mode3_clamp_and_unaligned_non_fast_k256() -> None:
    import dataclasses  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: E402, PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(20260754)

    # 1. Major-4: Corrupted `mode == 3` (`0xC000` in top 2 bits of `offset_local_u16[:-1]`)
    #    must branchlessly clamp via `umin.u32` to `mode == 2` (6-bit) with 0 SMEM OOB and
    #    bit-exact `torch.equal` parity against clean `force_mode=2` across fast_k256 & !fast_k256!
    for n, k, kg, m_list in [
        (
            70,
            512,
            256,
            (1, 3, 8, 24, 32),
        ),  # fast_k256 (M<=24) + M>24 general fallback, crosses 64-block page
        (37, 300, 256, (2,)),  # !fast_k256 (K % 32 != 0)
        (32, 256, 128, (3,)),  # !fast_k256 (k_group=128)
    ]:
        q = _sample_lut7_matrix(n, k, er=0.25, seed=9100 + n + k)
        rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
        ins = (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.4 + 0.8).contiguous()
        w_clean = pack_escape_int7_v2_for_gpu(
            q, rs, k_group=kg, input_scale=ins, force_mode=2, device=device
        )
        loc_corrupt = w_clean.offset_local_u16.clone()
        # Inject reserved/corrupt mode == 3 (top 2 bits = 11) on every data block
        loc_corrupt[:-1] = (loc_corrupt[:-1].to(torch.int32) | 0xC000).to(torch.uint16)
        w_mode3 = dataclasses.replace(w_clean, offset_local_u16=loc_corrupt)

        for m in m_list:
            x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            for variant in (1, 2, 3):
                y_clean = escape_int7_v2_gemm(x, w_clean, variant=variant)
                y_mode3 = escape_int7_v2_gemm(x, w_mode3, variant=variant)
                assert torch.equal(y_clean, y_mode3), (
                    f"mode==3 clamp mismatch on shape {(m, n, k, kg)} variant={variant}"
                )

    # 2. Major-2: Unaligned sliced `escape_values` (`data_ptr() & 0x3 != 0`) on `!fast_k256`
    #    (as well as `fast_k256`) must clone safely without misaligned `uint32_t` `__ldg` faults.
    for n, k, kg, m in [
        (35, 300, 256, 3),  # !fast_k256 (K % 32 != 0)
        (32, 256, 128, 2),  # !fast_k256 (k_group=128)
        (40, 256, 256, 32),  # !fast_k256 dispatch (M > 24 -> general_escape_int7_v2_fused_kernel)
        (40, 256, 256, 1),  # fast_k256 CP16
        (40, 256, 256, 8),  # fast_k256 TC small-M
    ]:
        q = _sample_lut7_matrix(n, k, er=0.22, seed=9200 + n + k + m)
        rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
        w_aligned = pack_escape_int7_v2_for_gpu(q, rs, k_group=kg, device=device)
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_expected = escape_int7_v2_gemm(x, w_aligned, variant=3)

        ev_len = int(w_aligned.escape_values.numel())
        backing = torch.zeros(ev_len + 16, dtype=torch.uint8, device=device)
        for byte_off in (1, 2, 3, 5, 6, 7):
            sliced_ev = backing[byte_off : byte_off + ev_len]
            sliced_ev.copy_(w_aligned.escape_values)
            assert (sliced_ev.data_ptr() & 0x3) == (byte_off & 0x3) != 0
            w_unaligned = dataclasses.replace(w_aligned, escape_values=sliced_ev)
            y_got = escape_int7_v2_gemm(x, w_unaligned, variant=3)
            assert torch.equal(y_got, y_expected), (
                f"Unaligned escape_values mismatch at byte_off={byte_off} shape={(m, n, k, kg)}"
            )

    # 3. Minor-1 & Minor-3: Reject empty (< 4B) escape stream & > 32-bit dimensions / stream length
    q_s = _sample_lut7_matrix(16, 256, er=0.18, seed=9300)
    rs_s = torch.ones(16, dtype=torch.float32, device=device)
    w_s = pack_escape_int7_v2_for_gpu(q_s, rs_s, k_group=256, device=device)
    x_s = torch.randn(2, 256, dtype=torch.bfloat16, device=device)

    # Empty 0-byte escape_values (0 & 3 == 0, previously slipped past `& 3 == 0`)
    empty_ev = torch.empty((0,), dtype=torch.uint8, device=device)
    try:
        escape_int7_v2_gemm(x_s, dataclasses.replace(w_s, escape_values=empty_ev), variant=3)
        raise AssertionError("Expected RuntimeError for empty 0-byte escape_values")
    except RuntimeError as exc:
        assert "escape_values" in str(exc)

    # Oversized M > INT32_MAX (zero-copy expand view so check triggers before allocation)
    x_huge_m = torch.empty((1, 256), dtype=torch.bfloat16, device=device).expand(((1 << 31), 256))
    try:
        torch.ops.bitloom.escape_int7_v2_gemm(
            x_huge_m,
            w_s.main_plane,
            w_s.escape_values,
            w_s.offset_page_bases,
            w_s.offset_local_u16,
            w_s.row_scale,
            None,
            3,
        )
        raise AssertionError("Expected RuntimeError for M > INT32_MAX")
    except RuntimeError as exc:
        assert "32-bit int" in str(exc)

    # Oversized escape_values > UINT32_MAX (zero-copy expand view, divisible by 4: 2^32)
    ev_huge = torch.empty((1,), dtype=torch.uint8, device=device).expand((1 << 32,))
    try:
        torch.ops.bitloom.escape_int7_v2_gemm(
            x_s,
            w_s.main_plane,
            ev_huge,
            w_s.offset_page_bases,
            w_s.offset_local_u16,
            w_s.row_scale,
            None,
            3,
        )
        raise AssertionError("Expected RuntimeError for escape_values.numel() > UINT32_MAX")
    except RuntimeError as exc:
        assert "UINT32_MAX" in str(exc)


if __name__ == "__main__":
    test_w075_csrc_invariants_when_present()
    print("[PASS] test_w075_csrc_invariants_when_present")
    test_w075_sm120_m24_dispatch_and_splitk_model_cpu()
    print("[PASS] test_w075_sm120_m24_dispatch_and_splitk_model_cpu")
    if _HAS_CUDA_SM80:
        test_w075_dense_small_m_and_m17_24_numerical_and_cudagraph()
        print("[PASS] test_w075_dense_small_m_and_m17_24_numerical_and_cudagraph")
        test_w075_tp2_moe_w2_k352_single_warp_parity_and_cudagraph()
        print("[PASS] test_w075_tp2_moe_w2_k352_single_warp_parity_and_cudagraph")
        test_w075_format_v2_mode3_clamp_and_unaligned_non_fast_k256()
        print("[PASS] test_w075_format_v2_mode3_clamp_and_unaligned_non_fast_k256")
    else:
        print("[SKIP] GPU tests skipped (no SM>=80 CUDA GPU in active Python environment)")
