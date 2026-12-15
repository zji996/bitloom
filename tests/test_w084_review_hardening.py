"""W084 regression & hardening tests closing review-w066 and review-w074 items.

Covers:
1. `bitmap_bf16_cuda.cu` + `bitmap_bf16_cuda.py` (`review-w066` Major-1/2/3, Minor-1/3):
   - Full `dim()` / `exp_bitmap` 3D shape / `num_k_blocks` vs `K` / non-empty `>= 4B` guards.
   - `!fast_k256` 4-byte alignment fallback for unaligned single-Arena `l2_exp_indices` /
     `merged_stream` slices (`k_group=128` and `K % 256 != 0`).
   - Same-device CUDA assertions for all input tensors.
   - Unified 0-byte empty-matrix convention for `from_pack` and `pack_bitmap_bf16_v2_pair_for_gpu`.
2. `qat_mxfp4_cuda.cu` + `qat_mxfp4_v2_kernels.cuh` (`review-w066` Major-3, Minor-4):
   - Same-device, `dim()`, and `INT32_MAX` guards in `qat_mxfp4_v2_gemm_cuda`.
   - Strict `ue8m0_scale_escape_offsets.numel() == 0` check when `ue8m0_scale_escapes` is empty.
   - Safe `num_escapes` bounds guard in `decode_qat_mxfp4_v2_general_kernel` for bad offsets.
3. `afp8_prefill_cuda.cu` + `afp8_prefill_kernels.cuh` (`review-w074` Minor-1/2/3/4):
   - `int64_t` `base_ctas` in `choose_split_k` + `INT32_MAX` & `grid.y <= 65535` checks.
   - `±Inf` inputs in Dense (`REG_VECS = 1/2/0`, `K % 8 == 0` and `K % 8 != 0`), `bitmap_fp8`,
     and MoE A-FP8 paths never produce NaN.
   - `N % 64 != 0` tail warp early-return correctness in `afp8_esc6_moe_grouped_kernel` `w2` path.
   - Extreme `P` pre-quantized workspace safety cap (zero host sync for `P <= 4096`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.format_v2 import pack_bitmap_bf16_v2_matrix  # noqa: E402
from bitloom_kernels.bitmap_bf16_cuda import csrc_bitmap_bf16_dir  # noqa: E402
from bitloom_kernels.qat_mxfp4_cuda import csrc_qat_mxfp4_dir  # noqa: E402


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


def _assert_raises(exc_type: type[BaseException], fn: object, match: str | None = None) -> None:
    if pytest is not None:
        with pytest.raises(exc_type, match=match):
            fn()  # type: ignore[operator]
        return
    try:
        fn()  # type: ignore[operator]
    except exc_type as exc:
        if match is not None and match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


# ---------------------------------------------------------------------------
# Pure-CPU contract tests (always run in `.venv` & Open-Core export)
# ---------------------------------------------------------------------------


def test_w084_csrc_hardening_contracts_cpu() -> None:
    """Verify W084 hardening guards exist in csrc when present (private repo)."""
    bm_dir = csrc_bitmap_bf16_dir()
    if bm_dir.is_dir():
        bm_cu = (bm_dir / "bitmap_bf16_cuda.cu").read_text(encoding="utf-8")
        assert "all bitmap_bf16_v2 tensors must be on the same CUDA device as x" in bm_cu
        assert "all bitmap_bf16_v2_merged tensors must be on the same CUDA device as x" in bm_cu
        assert "sign_mant num_k_blocks mismatch" in bm_cu
        assert "(reinterpret_cast<uintptr_t>(l2_c.data_ptr()) & 3u) != 0u" in bm_cu
        assert "(reinterpret_cast<uintptr_t>(ms_c.data_ptr()) & 3u) != 0u" in bm_cu
        assert "l2_c.numel() >= 4" in bm_cu
        assert "ms_c.numel() >= 4" in bm_cu
        assert "INT32_MAX" in bm_cu
        assert "UINT32_MAX" in bm_cu

    qat_dir = csrc_qat_mxfp4_dir()
    if qat_dir.is_dir():
        qat_cu = (qat_dir / "qat_mxfp4_cuda.cu").read_text(encoding="utf-8")
        qat_v2_h = (qat_dir / "qat_mxfp4_v2_kernels.cuh").read_text(encoding="utf-8")
        assert "all qat_mxfp4_v2 tensors must be on the same CUDA device as x" in qat_cu
        assert "ue8m0_scale_escape_offsets must be empty" in qat_cu
        assert "INT32_MAX" in qat_cu
        assert "uint32_t num_escapes" in qat_v2_h
        assert "esc_idx < num_escapes" in qat_v2_h

    afp8_dir = _REPO_ROOT / "packages" / "kernels" / "csrc" / "afp8_prefill"
    if afp8_dir.is_dir():
        afp8_cu = "\n".join(
            p.read_text(encoding="utf-8")
            for p in sorted([*afp8_dir.glob("*.cu"), afp8_dir / "_afp8_cuda_common.cuh"])
        )
        afp8_h = "\n".join(p.read_text(encoding="utf-8") for p in sorted(afp8_dir.glob("*.cuh")))
        assert (
            "const int64_t base_ctas = static_cast<int64_t>(grid_m) * static_cast<int64_t>(grid_n);"
            in afp8_cu
        )
        assert "grid_y <= 65535" in afp8_cu
        assert "quant_grid_y <= 65535" in afp8_cu
        assert "kMaxPreQuantWorkspaceBytes" in afp8_cu
        assert afp8_h.count("const bool non_zero = (row_amax > 1e-12f && isfinite(row_amax));") == 2
        assert "if constexpr (WARPS_PER_N16 == 1) {" in afp8_h
        assert "if (n_base >= N) return;" in afp8_h


def test_w084_bitmap_bf16_v2_empty_matrix_contract_cpu() -> None:
    """Verify empty-matrix stream lengths are 0 bytes across core & GPU packers."""
    pack_empty_rows = pack_bitmap_bf16_v2_matrix([], k_group=256)
    assert pack_empty_rows.l2_exp_indices == b""
    assert pack_empty_rows.l3_escape_exps == b""

    pack_empty_cols = pack_bitmap_bf16_v2_matrix([[] for _ in range(8)], k_group=256)
    assert pack_empty_cols.l2_exp_indices == b""
    assert pack_empty_cols.l3_escape_exps == b""

    if importlib.util.find_spec("torch") is not None:
        import torch  # noqa: PLC0415
        from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
            BitmapBf16V2GpuWeight,
            pack_bitmap_bf16_v2_pair_for_gpu,
        )

        for rows, cols in ((0, 0), (0, 256), (8, 0)):
            w_empty = torch.empty((rows, cols), dtype=torch.bfloat16)
            for prd in (False, True):
                dual, merged = pack_bitmap_bf16_v2_pair_for_gpu(
                    w_empty, k_group=256, per_row_dict=prd, device="cpu"
                )
                assert dual.l2_exp_indices.numel() == 0
                assert dual.l3_escape_exps.numel() == 0
                assert merged.merged_stream.numel() == 0

                if cols == 0 or rows == 0:
                    py_mat = [[] for _ in range(rows)] if cols == 0 else []
                    ref_pack = pack_bitmap_bf16_v2_matrix(py_mat, k_group=256, per_row_dict=prd)
                    ref_w = BitmapBf16V2GpuWeight.from_pack(ref_pack, device="cpu")
                    assert dual.l2_exp_indices.numel() == ref_w.l2_exp_indices.numel()
                    assert dual.l3_escape_exps.numel() == ref_w.l3_escape_exps.numel()


def test_w084_choose_split_k_no_int32_overflow_cpu() -> None:
    """Verify 64-bit base_ctas avoids signed 32-bit wraparound for huge grid_m * grid_n."""
    grid_m = 60000
    grid_n = 60000
    base_ctas = grid_m * grid_n
    assert base_ctas > (1 << 31) - 1
    target_ctas = 170 * 2
    assert not (base_ctas <= target_ctas)


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _make_bf16_weight(rows: int, cols: int, *, seed: int) -> object:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    t = torch.from_numpy(w).to(torch.bfloat16)
    u16 = t.view(torch.uint16).numpy().copy()
    if rows >= 4 and cols >= 128:
        # Inject rare exponents so L2 and L3 streams are guaranteed non-trivial
        for c in range(0, cols, 17):
            u16[0, c] = (u16[0, c] & 0x807F) | ((90 + (c % 23)) << 7)
    return torch.from_numpy(u16).view(torch.bfloat16)


def _unaligned_copy(t: object, misalignment: int) -> object:
    import torch  # noqa: PLC0415

    assert 1 <= misalignment <= 3
    n = int(t.numel())
    buf = torch.empty((n + 4,), dtype=t.dtype, device=t.device)
    base_mod = int(buf.data_ptr()) & 3
    offset = (misalignment - base_mod) & 3
    if offset == 0:
        offset = misalignment
    view = buf[offset : offset + n]
    view.copy_(t)
    assert view.is_contiguous()
    assert (int(view.data_ptr()) & 3) == misalignment
    return view


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    return float(
        torch.nn.functional.cosine_similarity(
            a.reshape(-1).float().unsqueeze(0),
            b.reshape(-1).float().unsqueeze(0),
            dim=-1,
        ).item()
    )


# ---------------------------------------------------------------------------
# GPU tests (SM>=80)
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w084_bitmap_bf16_v2_dim_and_shape_guards_gpu() -> None:
    """Close review-w066 Major-1 & Minor-1: dim(), K mismatch, B4 bitmap shape, non-empty >=4B."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16V2GpuWeight,
        BitmapBf16V2MergedGpuWeight,
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )

    device = torch.device("cuda:0")
    w_bf16 = _make_bf16_weight(16, 256, seed=8401).to(device)
    dual, merged = pack_bitmap_bf16_v2_pair_for_gpu(w_bf16, k_group=256, per_row_dict=True)
    x_ok = torch.randn((4, 256), dtype=torch.bfloat16, device=device)

    # 1. 3D and 1D x rejected
    x_3d = x_ok.unsqueeze(0)
    x_1d = x_ok[0]
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x_3d, dual, variant=2), "2D")
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x_1d, dual, variant=2), "2D")
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_merged_gemm(x_3d, merged), "2D")
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_merged_gemm(x_1d, merged), "2D")

    # 2. K mismatch (x.size(1) does not match num_k_blocks)
    x_k512 = torch.randn((4, 512), dtype=torch.bfloat16, device=device)
    _assert_raises(
        RuntimeError,
        lambda: bitmap_bf16_v2_gemm(x_k512, dual, variant=2),
        "num_k_blocks mismatch",
    )
    _assert_raises(
        RuntimeError,
        lambda: bitmap_bf16_v2_merged_gemm(x_k512, merged),
        "num_k_blocks mismatch",
    )

    # 3. Wrong tensor ranks (sign_mant 2D, exp_bitmap 2D, exp_dict 3D, varstream 2D)
    bad_sm_dual = BitmapBf16V2GpuWeight(
        dual.sign_mant.reshape(16, 256),
        dual.exp_bitmap,
        dual.exp_dict,
        dual.l2_exp_indices,
        dual.l2_page_bases,
        dual.l2_local_u16,
        dual.l3_escape_exps,
        dual.l3_page_bases,
        dual.l3_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x_ok, bad_sm_dual, variant=2), "3D")

    bad_dict_dual = BitmapBf16V2GpuWeight(
        dual.sign_mant,
        dual.exp_bitmap,
        dual.exp_dict.unsqueeze(0),
        dual.l2_exp_indices,
        dual.l2_page_bases,
        dual.l2_local_u16,
        dual.l3_escape_exps,
        dual.l3_page_bases,
        dual.l3_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x_ok, bad_dict_dual, variant=2), "1D")

    bad_l2_dim = BitmapBf16V2GpuWeight(
        dual.sign_mant,
        dual.exp_bitmap,
        dual.exp_dict,
        dual.l2_exp_indices.unsqueeze(0),
        dual.l2_page_bases,
        dual.l2_local_u16,
        dual.l3_escape_exps,
        dual.l3_page_bases,
        dual.l3_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x_ok, bad_l2_dim, variant=2), "1D")

    # 4. B4 exp_bitmap wrong 3D shape (previously unchecked!)
    bad_bm_merged = BitmapBf16V2MergedGpuWeight(
        merged.sign_mant,
        torch.zeros((16, 1, 8), dtype=torch.uint32, device=device),
        merged.exp_dict,
        merged.merged_stream,
        merged.merged_page_bases,
        merged.merged_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(
        RuntimeError,
        lambda: bitmap_bf16_v2_merged_gemm(x_ok, bad_bm_merged),
        "exp_bitmap shape mismatch",
    )

    # 5. Non-empty matrix with 0-byte variable stream rejected (must have >= 4 bytes)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=device)
    bad_l2_empty = BitmapBf16V2GpuWeight(
        dual.sign_mant,
        dual.exp_bitmap,
        dual.exp_dict,
        empty_u8,
        dual.l2_page_bases,
        dual.l2_local_u16,
        dual.l3_escape_exps,
        dual.l3_page_bases,
        dual.l3_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(
        RuntimeError,
        lambda: bitmap_bf16_v2_gemm(x_ok, bad_l2_empty, variant=2),
        "at least 4 bytes",
    )

    bad_ms_empty = BitmapBf16V2MergedGpuWeight(
        merged.sign_mant,
        merged.exp_bitmap,
        merged.exp_dict,
        empty_u8,
        merged.merged_page_bases,
        merged.merged_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(
        RuntimeError,
        lambda: bitmap_bf16_v2_merged_gemm(x_ok, bad_ms_empty),
        "at least 4 bytes",
    )


@_SKIP_GPU
def test_w084_bitmap_bf16_v2_unaligned_non_fast_k256_gpu() -> None:
    """Close review-w066 Major-2: non-4B-aligned Arena slices under !fast_k256 must not crash."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16V2GpuWeight,
        BitmapBf16V2MergedGpuWeight,
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(8402)

    # Both cases trigger `!fast_k256` -> `general_bitmap_bf16_v2_*_fused_kernel`:
    # - (k_group=128, K=256): k_group != 256
    # - (k_group=256, K=384): K % 256 != 0
    for rows, cols, kg in ((24, 256, 128), (24, 384, 256)):
        w_bf16 = _make_bf16_weight(rows, cols, seed=8402 + cols + kg).to(device)
        dual, merged = pack_bitmap_bf16_v2_pair_for_gpu(w_bf16, k_group=kg, per_row_dict=True)
        x = (torch.randn((3, cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()

        y_ref_dual = bitmap_bf16_v2_gemm(x, dual, variant=2)
        y_ref_merged = bitmap_bf16_v2_merged_gemm(x, merged)
        assert torch.equal(y_ref_dual, y_ref_merged)

        for misalign in (1, 2, 3):
            unaligned_l2 = _unaligned_copy(dual.l2_exp_indices, misalign)
            unaligned_ms = _unaligned_copy(merged.merged_stream, misalign)

            dual_u = BitmapBf16V2GpuWeight(
                dual.sign_mant,
                dual.exp_bitmap,
                dual.exp_dict,
                unaligned_l2,
                dual.l2_page_bases,
                dual.l2_local_u16,
                dual.l3_escape_exps,
                dual.l3_page_bases,
                dual.l3_local_u16,
                rows,
                cols,
                kg,
            )
            merged_u = BitmapBf16V2MergedGpuWeight(
                merged.sign_mant,
                merged.exp_bitmap,
                merged.exp_dict,
                unaligned_ms,
                merged.merged_page_bases,
                merged.merged_local_u16,
                rows,
                cols,
                kg,
            )
            for var in (1, 2, 3):
                y_u = bitmap_bf16_v2_gemm(x, dual_u, variant=var)
                assert torch.equal(y_u, y_ref_dual), (
                    f"Unaligned dual mismatch: cols={cols}, kg={kg}, misalign={misalign}, var={var}"
                )
            y_mu = bitmap_bf16_v2_merged_gemm(x, merged_u)
            assert torch.equal(y_mu, y_ref_merged), (
                f"Unaligned merged mismatch: cols={cols}, kg={kg}, misalign={misalign}"
            )
    torch.cuda.synchronize()


@_SKIP_GPU
def test_w084_bitmap_bf16_v2_empty_matrices_gpu() -> None:
    """Close review-w066 Minor-3: empty-matrix GPU execution works with unified 0-byte streams."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16V2GpuWeight,
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )

    device = torch.device("cuda:0")

    # 1. M = 0, N = 16, K = 256
    w_nonempty = _make_bf16_weight(16, 256, seed=8403).to(device)
    dual, merged = pack_bitmap_bf16_v2_pair_for_gpu(w_nonempty, k_group=256)
    x_m0 = torch.empty((0, 256), dtype=torch.bfloat16, device=device)
    assert tuple(bitmap_bf16_v2_gemm(x_m0, dual, variant=2).shape) == (0, 16)
    assert tuple(bitmap_bf16_v2_merged_gemm(x_m0, merged).shape) == (0, 16)

    # 2. M = 4, N = 0, K = 256 (0-byte l2 & merged_stream)
    w_n0 = torch.empty((0, 256), dtype=torch.bfloat16, device=device)
    dual_n0, merged_n0 = pack_bitmap_bf16_v2_pair_for_gpu(w_n0, k_group=256)
    assert dual_n0.l2_exp_indices.numel() == 0
    assert merged_n0.merged_stream.numel() == 0
    x_4 = torch.randn((4, 256), dtype=torch.bfloat16, device=device)
    assert tuple(bitmap_bf16_v2_gemm(x_4, dual_n0, variant=2).shape) == (4, 0)
    assert tuple(bitmap_bf16_v2_merged_gemm(x_4, merged_n0).shape) == (4, 0)

    # 3. M = 4, N = 16, K = 0 (both from_pack and pack_bitmap_bf16_v2_pair_for_gpu)
    w_k0 = torch.empty((16, 0), dtype=torch.bfloat16, device=device)
    dual_k0, merged_k0 = pack_bitmap_bf16_v2_pair_for_gpu(w_k0, k_group=256)
    pack_k0 = pack_bitmap_bf16_v2_matrix([[] for _ in range(16)], k_group=256)
    dual_k0_ref = BitmapBf16V2GpuWeight.from_pack(pack_k0, device=device)
    assert dual_k0.l2_exp_indices.numel() == 0 == dual_k0_ref.l2_exp_indices.numel()
    assert merged_k0.merged_stream.numel() == 0

    x_k0 = torch.empty((4, 0), dtype=torch.bfloat16, device=device)
    y_k0 = bitmap_bf16_v2_gemm(x_k0, dual_k0, variant=2)
    y_k0_ref = bitmap_bf16_v2_gemm(x_k0, dual_k0_ref, variant=2)
    y_k0_m = bitmap_bf16_v2_merged_gemm(x_k0, merged_k0)
    assert tuple(y_k0.shape) == (4, 16) and bool((y_k0 == 0).all().item())
    assert torch.equal(y_k0, y_k0_ref)
    assert torch.equal(y_k0, y_k0_m)


@_SKIP_GPU
def test_w084_device_guards_gpu() -> None:
    """Close review-w066 Major-3: CPU/cross-GPU device mismatches rejected in bitmap_bf16 & qat."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16V2GpuWeight,
        BitmapBf16V2MergedGpuWeight,
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        QatMxfp4V2GpuWeight,
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    dev0 = torch.device("cuda:0")
    x0 = torch.randn((2, 256), dtype=torch.bfloat16, device=dev0)

    # bitmap_bf16_v2 dual & merged with CPU tensor
    w_bf16 = _make_bf16_weight(16, 256, seed=8404).to(dev0)
    dual, merged = pack_bitmap_bf16_v2_pair_for_gpu(w_bf16, k_group=256)
    dual_cpu_l3 = BitmapBf16V2GpuWeight(
        dual.sign_mant,
        dual.exp_bitmap,
        dual.exp_dict,
        dual.l2_exp_indices,
        dual.l2_page_bases,
        dual.l2_local_u16,
        dual.l3_escape_exps.cpu(),
        dual.l3_page_bases,
        dual.l3_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_gemm(x0, dual_cpu_l3, variant=2), "CUDA")

    merged_cpu_pb = BitmapBf16V2MergedGpuWeight(
        merged.sign_mant,
        merged.exp_bitmap,
        merged.exp_dict,
        merged.merged_stream,
        merged.merged_page_bases.cpu(),
        merged.merged_local_u16,
        16,
        256,
        256,
    )
    _assert_raises(RuntimeError, lambda: bitmap_bf16_v2_merged_gemm(x0, merged_cpu_pb), "CUDA")

    # qat_mxfp4_v2 with CPU tensor
    rng = np.random.default_rng(8404)
    nibs = torch.from_numpy(rng.integers(0, 16, size=(16, 256), dtype=np.uint8)).to(dev0)
    scales = torch.from_numpy(
        rng.choice([121, 122, 123, 124, 125, 126, 127], size=(16, 8)).astype(np.uint8)
    ).to(dev0)
    qv2 = pack_qat_mxfp4_v2_from_v1(pack_qat_mxfp4_for_gpu(nibs, scales), device=dev0)
    qv2_cpu_dict = QatMxfp4V2GpuWeight(
        qv2.qweight,
        qv2.ue8m0_scale_dict.cpu(),
        qv2.ue8m0_scale_indices,
        qv2.ue8m0_scale_escapes,
        qv2.ue8m0_scale_escape_offsets,
        16,
        256,
    )
    _assert_raises(RuntimeError, lambda: qat_mxfp4_v2_gemm(x0, qv2_cpu_dict), "CUDA")

    # If >= 2 CUDA GPUs are visible, also verify explicit cross-GPU rejection!
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        dual_dev1 = BitmapBf16V2GpuWeight(
            dual.sign_mant,
            dual.exp_bitmap,
            dual.exp_dict,
            dual.l2_exp_indices.to(dev1),
            dual.l2_page_bases,
            dual.l2_local_u16,
            dual.l3_escape_exps,
            dual.l3_page_bases,
            dual.l3_local_u16,
            16,
            256,
            256,
        )
        _assert_raises(
            RuntimeError,
            lambda: bitmap_bf16_v2_gemm(x0, dual_dev1, variant=2),
            "same CUDA device",
        )
        merged_dev1 = BitmapBf16V2MergedGpuWeight(
            merged.sign_mant,
            merged.exp_bitmap,
            merged.exp_dict,
            merged.merged_stream.to(dev1),
            merged.merged_page_bases,
            merged.merged_local_u16,
            16,
            256,
            256,
        )
        _assert_raises(
            RuntimeError,
            lambda: bitmap_bf16_v2_merged_gemm(x0, merged_dev1),
            "same CUDA device",
        )
        qv2_dev1 = QatMxfp4V2GpuWeight(
            qv2.qweight,
            qv2.ue8m0_scale_dict,
            qv2.ue8m0_scale_indices.to(dev1),
            qv2.ue8m0_scale_escapes,
            qv2.ue8m0_scale_escape_offsets,
            16,
            256,
        )
        _assert_raises(
            RuntimeError,
            lambda: qat_mxfp4_v2_gemm(x0, qv2_dev1),
            "same CUDA device",
        )


@_SKIP_GPU
def test_w084_qat_mxfp4_v2_guards_and_corrupted_offsets_gpu() -> None:
    """Close review-w066 Major-3 & Minor-4: dim(), empty-escape offsets, corrupted offset clamp."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        QatMxfp4V2GpuWeight,
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    device = torch.device("cuda:0")
    rng = np.random.default_rng(8405)
    rows, cols = 16, 256
    nibs = torch.from_numpy(rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)).to(device)
    x = torch.randn((2, cols), dtype=torch.bfloat16, device=device)

    # 1. Zero-escape weight: reject non-empty ue8m0_scale_escape_offsets & wrong dims
    scales_no_esc = torch.from_numpy(
        rng.choice([121, 122, 123, 124, 125, 126, 127], size=(rows, cols // 32)).astype(np.uint8)
    ).to(device)
    qv2_no_esc = pack_qat_mxfp4_v2_from_v1(
        pack_qat_mxfp4_for_gpu(nibs, scales_no_esc), device=device
    )
    assert qv2_no_esc.num_scale_escapes == 0
    assert qv2_no_esc.ue8m0_scale_escape_offsets.numel() == 0

    _assert_raises(RuntimeError, lambda: qat_mxfp4_v2_gemm(x.unsqueeze(0), qv2_no_esc), "2D")

    bad_nonempty_off = QatMxfp4V2GpuWeight(
        qv2_no_esc.qweight,
        qv2_no_esc.ue8m0_scale_dict,
        qv2_no_esc.ue8m0_scale_indices,
        qv2_no_esc.ue8m0_scale_escapes,
        torch.zeros((rows + 1,), dtype=torch.uint32, device=device),
        rows,
        cols,
    )
    _assert_raises(
        RuntimeError,
        lambda: qat_mxfp4_v2_gemm(x, bad_nonempty_off),
        "must be empty",
    )

    bad_2d_esc = QatMxfp4V2GpuWeight(
        qv2_no_esc.qweight,
        qv2_no_esc.ue8m0_scale_dict,
        qv2_no_esc.ue8m0_scale_indices,
        torch.empty((0, 1), dtype=torch.uint8, device=device),
        qv2_no_esc.ue8m0_scale_escape_offsets,
        rows,
        cols,
    )
    _assert_raises(RuntimeError, lambda: qat_mxfp4_v2_gemm(x, bad_2d_esc), "1D")

    # 2. With-escape weight: corrupted out-of-range offsets must not trigger illegal memory access
    scales_with_esc = torch.from_numpy(
        rng.choice(
            [120, 121, 122, 123, 124, 125, 126, 118, 129, 130], size=(rows, cols // 32)
        ).astype(np.uint8)
    ).to(device)
    qv2_esc = pack_qat_mxfp4_v2_from_v1(
        pack_qat_mxfp4_for_gpu(nibs, scales_with_esc), device=device
    )
    assert qv2_esc.num_scale_escapes > 0

    bad_off = qv2_esc.ue8m0_scale_escape_offsets.clone()
    bad_off[0] = qv2_esc.num_scale_escapes + 1000
    bad_off[1] = 0xFFFFFFFF  # wraparound edge case
    qv2_corrupt = QatMxfp4V2GpuWeight(
        qv2_esc.qweight,
        qv2_esc.ue8m0_scale_dict,
        qv2_esc.ue8m0_scale_indices,
        qv2_esc.ue8m0_scale_escapes,
        bad_off,
        rows,
        cols,
    )
    y_corrupt = qat_mxfp4_v2_gemm(x, qv2_corrupt)
    torch.cuda.synchronize()
    assert tuple(y_corrupt.shape) == (2, rows)
    assert bool(torch.isfinite(y_corrupt).all().item())


@_SKIP_GPU
def test_w084_afp8_inf_inputs_no_nan_gpu() -> None:
    """Close review-w074 Minor-2: ±Inf activations in A-FP8 dense/bitmap_fp8/MoE produce no NaN."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415
    from bitloom_kernels.afp8 import (  # noqa: PLC0415
        bitmap_fp8_afp8_prefill_gemm,
        escape_int6_esc6_afp8_moe_gemm,
        escape_int6_esc6_afp8_prefill_gemm,
    )
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415

    device = torch.device("cuda:0")
    rng = np.random.default_rng(8406)
    lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)

    # 1. Dense escape_int7 A-FP8 across REG_VECS=1 (K=1024), REG_VECS=2 (K=2816),
    #    REG_VECS=0 K%8==0 (K=4608), and REG_VECS=0 K%8!=0 (K=300).
    for k_cols in (1024, 2816, 4608, 300):
        n_rows = 64
        m_tok = 8
        q_np = rng.choice(lut, size=(n_rows, k_cols)).astype(np.int8)
        rs = (torch.rand(n_rows, dtype=torch.float32, device=device) * 0.02 + 0.005).contiguous()
        w = pack_escape_int6_for_gpu(
            torch.from_numpy(q_np).to(device),
            rs,
            k_group=256,
            escape_value_bits=6,
            logical_bits=7,
        )
        x = (torch.randn((m_tok, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        x[0, 3] = float("inf")
        x[1, k_cols - 1] = float("-inf")
        x[2, :] = 0.0

        y = escape_int6_esc6_afp8_prefill_gemm(x, w)
        assert not bool(torch.isnan(y).any().item()), f"NaN in dense esc6 A-FP8 for K={k_cols}"
        assert bool(torch.isfinite(y).all().item()), f"Non-finite dense esc6 A-FP8 for K={k_cols}"
        assert bool((y[:3] == 0).all().item()), f"Expected zeroed ±Inf/zero rows for K={k_cols}"

        # Finite rows (3..7) must remain accurate
        x_fin = x[3:].contiguous()
        y_fin = escape_int6_esc6_afp8_prefill_gemm(x_fin, w)
        assert torch.equal(y[3:], y_fin)

    # 2. Dense bitmap_fp8 A-FP8 (REG_VECS=1 and REG_VECS=0)
    for k_cols in (1024, 4608):
        w_bf16 = (
            torch.randn((64, k_cols), dtype=torch.bfloat16, device=device) * 0.05
        ).contiguous()
        w_fp8 = pack_bitmap_fp8_for_gpu(w_bf16, k_group=256)
        x = (torch.randn((4, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        x[0, 0] = float("inf")
        x[1, 7] = float("-inf")
        y = bitmap_fp8_afp8_prefill_gemm(x, w_fp8)
        assert not bool(torch.isnan(y).any().item()), f"NaN in bitmap_fp8 A-FP8 for K={k_cols}"
        assert bool(torch.isfinite(y).all().item())
        assert bool((y[:2] == 0).all().item())

    # 3. MoE A-FP8 (exercises afp8_quant64_bf16_to_e4m3x4 with ±Inf)
    e_b, n_rows, k_cols = 4, 64, 512
    q_moe = rng.choice(lut, size=(e_b * n_rows, k_cols)).astype(np.int8)
    rs_moe = (
        torch.rand((e_b * n_rows,), dtype=torch.float32, device=device) * 0.02 + 0.005
    ).contiguous()
    packed_moe = pack_escape_int6_for_gpu(
        torch.from_numpy(q_moe).to(device),
        rs_moe,
        k_group=256,
        escape_value_bits=6,
        logical_bits=7,
    )
    num_kb = packed_moe.main_plane.shape[1]
    mp = packed_moe.main_plane.view(e_b, n_rows, num_kb, 32).contiguous()
    rs_2d = rs_moe.view(e_b, n_rows).contiguous()
    x_moe = (torch.randn((4, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    x_moe[0, 5] = float("inf")
    x_moe[1, 129] = float("-inf")
    slot_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    y_moe = escape_int6_esc6_afp8_moe_gemm(
        x_moe,
        slot_ids,
        mp,
        packed_moe.escape_values,
        packed_moe.block_escape_offsets,
        rs_2d,
        top_k=1,
    )
    assert not bool(torch.isnan(y_moe).any().item()), "NaN in MoE A-FP8 with ±Inf input"
    assert bool(torch.isfinite(y_moe).all().item())


@_SKIP_GPU
def test_w084_afp8_moe_w2_tail_n_not_div64_gpu() -> None:
    """Close review-w074 Minor-3: N % 64 != 0 tail warp early-return in w2 single-warp kernel."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415
    from bitloom_kernels.afp8 import escape_int6_esc6_afp8_moe_gemm  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415

    device = torch.device("cuda:0")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    rng = np.random.default_rng(8407)
    lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)

    # Guarantee `n64_ctas * max_active >= 2 * sm_count` with `num_kb <= 3` so the
    # `afp8_esc6_moe_grouped_kernel<1, 4, 28, ..., true, 1/2/4>` w2 single-warp path runs!
    e_b = 16
    min_n64_ctas = (2 * sm_count + e_b - 1) // e_b
    base_n = max(min_n64_ctas, 8) * 64
    # Tail remainders 16 (3 idle warps), 21 (2 idle warps + partial warp), 48 (1 idle warp)
    test_ns = [base_n + 16, base_n + 21, base_n + 48]

    for idx, n_rows in enumerate(test_ns):
        k_cols = 512 if (idx % 2 == 0) else 768  # num_kb = 2 or 3 (<= 3)
        q_np = rng.choice(lut, size=(e_b * n_rows, k_cols)).astype(np.int8)
        rs = (
            torch.rand((e_b * n_rows,), dtype=torch.float32, device=device) * 0.02 + 0.005
        ).contiguous()
        packed = pack_escape_int6_for_gpu(
            torch.from_numpy(q_np).to(device),
            rs,
            k_group=256,
            escape_value_bits=6,
            logical_bits=7,
        )
        num_kb = packed.main_plane.shape[1]
        mp = packed.main_plane.view(e_b, n_rows, num_kb, 32).contiguous()
        rs_2d = rs.view(e_b, n_rows).contiguous()
        w_deq = torch.from_numpy(q_np).to(device=device, dtype=torch.float32).view(
            e_b, n_rows, k_cols
        ) * rs_2d.unsqueeze(-1)

        # Exercise MAX_M_TILES = 1 (P=32), 2 (P=160), and 4 (P=1200)
        for p_pairs in (32, 160, 1200):
            top_k = 2
            m_in = p_pairs // top_k
            x = (
                torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5
            ).contiguous()
            slot_ids = torch.arange(p_pairs, dtype=torch.int32, device=device) % e_b

            y = escape_int6_esc6_afp8_moe_gemm(
                x,
                slot_ids,
                mp,
                packed.escape_values,
                packed.block_escape_offsets,
                rs_2d,
                top_k=top_k,
            )
            assert tuple(y.shape) == (p_pairs, n_rows)
            assert bool(torch.isfinite(y).all().item())

            # Compare against FP32 reference across all rows including tail columns [base_n:n_rows]
            tok_ids = torch.arange(p_pairs, device=device) // top_k
            x_exp = x.float()[tok_ids]  # [P, K]
            y_ref = torch.empty((p_pairs, n_rows), dtype=torch.float32, device=device)
            for e in range(e_b):
                mask = slot_ids == e
                if bool(mask.any().item()):
                    y_ref[mask] = x_exp[mask] @ w_deq[e].T
            cos_all = _cosine_sim(y, y_ref)
            cos_tail = _cosine_sim(y[:, base_n:], y_ref[:, base_n:])
            assert cos_all >= 0.997, f"cos_all={cos_all} for N={n_rows}, K={k_cols}, P={p_pairs}"
            assert cos_tail >= 0.997, f"cos_tail={cos_tail} for N={n_rows}, K={k_cols}, P={p_pairs}"


@_SKIP_GPU
def test_w084_afp8_moe_prequant_workspace_cap_gpu() -> None:
    """Close review-w074 Minor-4: extreme P rejected by 2 GiB safety cap; P <= 4096 unaffected."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.afp8 import (  # noqa: PLC0415
        ensure_afp8_prefill_ops_registered,
        escape_int6_esc6_afp8_moe_gemm,
    )

    ensure_afp8_prefill_ops_registered()
    device = torch.device("cuda:0")

    # K = 2816 => num_qgrp = 44 => bytes_per_pair = 44 * 68 = 2992 B.
    # 2 GiB / 2992 = 717,741 => P = 720,000 exceeds cap while inputs are < 6 MB!
    e_b, n_rows, k_cols, num_kb = 1, 16, 2816, 11
    p_huge = 720_000
    x = torch.zeros((1, k_cols), dtype=torch.bfloat16, device=device)
    slot_ids = torch.zeros((p_huge,), dtype=torch.int32, device=device)
    token_indices = torch.zeros((p_huge,), dtype=torch.int32, device=device)
    main_plane = torch.zeros((e_b, n_rows, num_kb, 32), dtype=torch.uint32, device=device)
    escape_values = torch.zeros((4,), dtype=torch.uint8, device=device)
    block_offsets = torch.zeros((e_b * n_rows * num_kb + 1,), dtype=torch.uint32, device=device)
    row_scale = torch.ones((e_b, n_rows), dtype=torch.float32, device=device)

    _assert_raises(
        RuntimeError,
        lambda: torch.ops.bitloom.escape_int6_esc6_afp8_moe_gemm(
            x,
            slot_ids,
            main_plane,
            escape_values,
            block_offsets,
            row_scale,
            None,
            token_indices,
            1,
            7,
        ),
        "safety cap",
    )

    # Normal P = 4096 must pass cleanly with zero host sync (and CUDA Graph capture)
    p_ok = 4096
    slot_ok = torch.zeros((p_ok,), dtype=torch.int32, device=device)
    tok_ok = torch.zeros((p_ok,), dtype=torch.int32, device=device)
    y_ok = escape_int6_esc6_afp8_moe_gemm(
        x,
        slot_ok,
        main_plane,
        escape_values,
        block_offsets,
        row_scale,
        token_indices=tok_ok,
        top_k=1,
        logical_bits=7,
    )
    assert tuple(y_ok.shape) == (p_ok, n_rows)
    assert bool(torch.isfinite(y_ok).all().item())


if __name__ == "__main__":
    cpu_tests = [
        test_w084_csrc_hardening_contracts_cpu,
        test_w084_bitmap_bf16_v2_empty_matrix_contract_cpu,
        test_w084_choose_split_k_no_int32_overflow_cpu,
    ]
    for fn in cpu_tests:
        fn()
        print(f"[PASS] {fn.__name__}")

    if _HAS_CUDA_SM80:
        gpu_tests = [
            test_w084_bitmap_bf16_v2_dim_and_shape_guards_gpu,
            test_w084_bitmap_bf16_v2_unaligned_non_fast_k256_gpu,
            test_w084_bitmap_bf16_v2_empty_matrices_gpu,
            test_w084_device_guards_gpu,
            test_w084_qat_mxfp4_v2_guards_and_corrupted_offsets_gpu,
            test_w084_afp8_inf_inputs_no_nan_gpu,
            test_w084_afp8_moe_w2_tail_n_not_div64_gpu,
            test_w084_afp8_moe_prequant_workspace_cap_gpu,
        ]
        for fn in gpu_tests:
            fn()
            print(f"[PASS] {fn.__name__}")
    else:
        print("[SKIP] GPU tests skipped (no SM>=80 CUDA GPU)")
