"""W122 (MoE-A3) Grouped BF16 Tensor Core MMA Super Expert tests.

Covers:
1. Pure-CPU dispatch & API contracts:
   - `_moe_dispatch.py` builds `s_prebuilt` at `P >= 33` (skipping `P = 24` zero-hit overhead)
     with single-ownership of `hit_counter` (`hit_counter=None` passed to `bf16_indexed_moe_gemm`
     when `s_prebuilt` is present).
   - `_ops_moe.py` handles `use_pairs_as_tokens=True` consistently with and without
     `prebuilt_groups`.
   - Static CUDA source contracts for `bf16_indexed_moe_grouped_tc_kernel` and `wk[k]` stack fix.
2. GPU numerical parity against FP32 reference:
   - Gemma4 & Qwen4 shapes (`K = 704, 2816, 512, 2048`), odd K32 (`K = 32, 96`),
     non-multiple-of-16 `N`, and `K = 40` (`K % 8 == 0, K % 32 != 0`) / `K = 35` safe fallbacks.
   - `P = 24, 96, 192, 384, 768` across `E_s = 1, 2, 4, 20` (all tile geometries & `MAX_M_TILES`).
   - Exact `hit_counter` single-counting and `skip_invalid_zero=True` non-overwrite checks.
3. Full `torch.cuda.CUDAGraph` capture + route-mutated replay across:
   - zero Super hits, all Super hits (hot multi-pass), mixed backbone+Super hits,
     and all-masked (`slot == -1`) EP rank batches.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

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


# ---------------------------------------------------------------------------
# Pure-CPU Contract Tests
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], *, dtype: str = "bf16", device: str = "cuda:0"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> _FakeTensor:
        return self

    def to(self, dtype: str) -> _FakeTensor:
        return _FakeTensor(self.shape, dtype=dtype, device=self.device)


def test_w122_ops_moe_use_pairs_as_tokens_without_prebuilt_cpu() -> None:
    """`bf16_indexed_moe_gemm` must set `tok_idx=None, top_k=1` when `use_pairs_as_tokens=True`."""
    from bitloom_kernels import _ops_moe  # noqa: PLC0415

    calls: list[dict[str, object]] = []

    def _fake_bf16_op(x, slots, w, tok_idx, top_k, hit_counter):
        calls.append({"op": "base", "tok_idx": tok_idx, "top_k": top_k})
        return _FakeTensor((slots.shape[0], w.shape[1]))

    def _fake_bf16_out_op(
        x, slots, w, out_buf, tok_idx, top_k, hit_counter, skip_invalid_zero, ae, go, sp, st, mc
    ):
        calls.append(
            {
                "op": "out",
                "tok_idx": tok_idx,
                "top_k": top_k,
                "st": st,
                "sp": sp,
                "hit_counter": hit_counter,
            }
        )
        return out_buf

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.int32 = "i32"
    fake_torch.empty = lambda shape, dtype=None, device=None: _FakeTensor(
        shape, dtype=dtype or "bf16", device=device or "cuda:0"
    )
    fake_torch.ops = types.SimpleNamespace(
        bitloom=types.SimpleNamespace(
            bf16_indexed_moe_gemm=_fake_bf16_op,
            bf16_indexed_moe_gemm_out=_fake_bf16_out_op,
        )
    )

    x = _FakeTensor((32, 704))
    slots = _FakeTensor((32,), dtype="i32")
    weight = _FakeTensor((4, 2816, 704))
    tok_in = _FakeTensor((32,), dtype="i32")

    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch.object(_ops_moe, "_ensure_escape_int6_ready", return_value=None),
    ):
        # 1. Without prebuilt_groups, base op: use_pairs_as_tokens overrides top_k=8 & token_indices
        _ops_moe.bf16_indexed_moe_gemm(
            x,
            slots,
            weight,
            token_indices=tok_in,
            top_k=8,
            use_pairs_as_tokens=True,
        )
        assert calls[-1] == {"op": "base", "tok_idx": None, "top_k": 1}

        # 2. Without prebuilt_groups, out op: use_pairs_as_tokens overrides top_k=8 & token_indices
        out_buf = _FakeTensor((32, 2816))
        _ops_moe.bf16_indexed_moe_gemm(
            x,
            slots,
            weight,
            token_indices=tok_in,
            top_k=8,
            out=out_buf,
            skip_invalid_zero=True,
            use_pairs_as_tokens=True,
        )
        assert calls[-1]["op"] == "out"
        assert calls[-1]["tok_idx"] is None
        assert calls[-1]["top_k"] == 1
        assert calls[-1]["st"] is None

        # 3. With prebuilt_groups: eff_st switches from st to sp and eff_top_k == 1
        sp_tok = _FakeTensor((32,), dtype="i32")
        st_tok = _FakeTensor((32,), dtype="i32")
        prebuilt = (
            _FakeTensor((4,), dtype="i32"),
            _FakeTensor((5,), dtype="i32"),
            sp_tok,
            st_tok,
            _FakeTensor((2,), dtype="i32"),
        )
        _ops_moe.bf16_indexed_moe_gemm(
            x,
            slots,
            weight,
            top_k=8,
            out=out_buf,
            skip_invalid_zero=True,
            prebuilt_groups=prebuilt,
            use_pairs_as_tokens=True,
        )
        assert calls[-1]["op"] == "out"
        assert calls[-1]["tok_idx"] is None
        assert calls[-1]["top_k"] == 1
        assert calls[-1]["st"] is sp_tok


def test_w122_moe_dispatch_super_prebuilt_threshold_and_single_hit_owner_cpu() -> None:
    """`_moe_dispatch.py` skips `s_prebuilt` at P=24 and enables it at P>=33 (single hit owner)."""
    # Ensure facade module is imported so mock.patch targets resolve cleanly
    import bitloom_vllm.moe  # noqa: F401, PLC0415
    from bitloom_vllm._moe_dispatch import _moe_apply_routed_cuda  # noqa: PLC0415
    from bitloom_vllm._moe_policy import ReverseMoEPartition  # noqa: PLC0415

    events: dict[str, list[dict[str, object]]] = {"build": [], "super": []}

    def _spy_build(slots, num_experts, **kwargs):
        tok = ("grp", int(num_experts), len(events["build"]))
        events["build"].append({"num_experts": int(num_experts), "kwargs": kwargs, "token": tok})
        return tok

    def _spy_super(x, slots, w, **kwargs):
        events["super"].append({"kwargs": kwargs})
        return kwargs.get("out") or _FakeTensor((slots.shape[0], w.shape[1]))

    def _spy_act(gu, activation="silu", **kwargs):
        return _FakeTensor((gu.shape[0], gu.shape[1] // 2))

    def _spy_combine(out_buf, s_out, eff_w, top_k, **kwargs):
        return _FakeTensor((eff_w.shape[0] // top_k, out_buf.shape[1]))

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.is_grad_enabled = lambda: False
    fake_torch.empty = lambda shape, dtype=None, device=None: _FakeTensor(
        shape, dtype=dtype or "bf16", device=device or "cuda:0"
    )
    fake_torch.zeros = fake_torch.empty

    hit_buf = _FakeTensor((1,), dtype="i32")
    layer = types.SimpleNamespace(
        bitloom_partition=ReverseMoEPartition(
            layer_name="layers.0.experts",
            num_experts=4,
            backbone_expert_ids=(),
            super_expert_ids=(0, 1, 2, 3),
        ),
        bitloom_hidden_size=2816,
        bitloom_intermediate_size=704,
        bitloom_num_experts=4,
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_logical_bits=7,
        bitloom_super_w13=_FakeTensor((4, 1408, 2816)),
        bitloom_super_w2=_FakeTensor((4, 2816, 704)),
        bitloom_super_hit_count=hit_buf,
    )
    method = types.SimpleNamespace(
        layer_spec=types.SimpleNamespace(logical_bits=7),
        stats={"backbone_kernel_calls": 0, "super_kernel_calls": 0},
    )

    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("bitloom_vllm.moe.escape_int6_moe_build_groups", side_effect=_spy_build),
        mock.patch("bitloom_vllm.moe.bf16_indexed_moe_gemm", side_effect=_spy_super),
        mock.patch("bitloom_vllm.moe.moe_gated_act", side_effect=_spy_act),
        mock.patch("bitloom_vllm.moe.moe_weighted_combine", side_effect=_spy_combine),
    ):
        # 1. P=24 (B=1 decode, M=3, top_k=8): NO s_prebuilt build; W13 owns hit_counter
        _moe_apply_routed_cuda(
            method,
            layer,
            _FakeTensor((3, 2816)),
            _FakeTensor((24,), dtype="i32"),
            _FakeTensor((24,), dtype="i32"),
            8,
            activation="gelu_tanh",
            eff_weights=_FakeTensor((24,), dtype="f32"),
        )
        assert len(events["build"]) == 0
        assert len(events["super"]) == 2
        assert events["super"][0]["kwargs"]["prebuilt_groups"] is None
        assert events["super"][0]["kwargs"]["hit_counter"] is hit_buf
        assert events["super"][1]["kwargs"]["prebuilt_groups"] is None
        assert events["super"][1]["kwargs"]["use_pairs_as_tokens"] is True

        # 2. P=48 & P=192 (P >= 33): s_prebuilt built ONCE with hit_counter; W13/W2 hit_counter=None
        for m_tok in (6, 24):
            events["build"].clear()
            events["super"].clear()
            p_len = m_tok * 8
            _moe_apply_routed_cuda(
                method,
                layer,
                _FakeTensor((m_tok, 2816)),
                _FakeTensor((p_len,), dtype="i32"),
                _FakeTensor((p_len,), dtype="i32"),
                8,
                activation="gelu_tanh",
                eff_weights=_FakeTensor((p_len,), dtype="f32"),
            )
            assert len(events["build"]) == 1
            assert events["build"][0]["num_experts"] == 4
            assert events["build"][0]["kwargs"]["hit_counter"] is hit_buf
            tok = events["build"][0]["token"]
            assert len(events["super"]) == 2
            assert events["super"][0]["kwargs"]["prebuilt_groups"] is tok
            assert events["super"][0]["kwargs"]["hit_counter"] is None
            assert events["super"][1]["kwargs"]["prebuilt_groups"] is tok
            assert events["super"][1]["kwargs"].get("hit_counter") is None
            assert events["super"][1]["kwargs"]["use_pairs_as_tokens"] is True


def test_w122_cuda_source_contracts_cpu() -> None:
    """Static source checks for W122 TC kernel and 0B stack fix (skipped in csrc-free export)."""
    csrc = _REPO_ROOT / "packages" / "kernels" / "csrc" / "escape_int6"
    aux_cuh = csrc / "_v1_moe_aux.cuh"
    aux_cu = csrc / "escape_int6_moe_aux_cuda.cu"
    if not aux_cuh.exists():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    cuh_txt = aux_cuh.read_text(encoding="utf-8")
    cu_txt = aux_cu.read_text(encoding="utf-8")
    assert "bf16_indexed_moe_grouped_tc_kernel" in cuh_txt
    assert "mma_m16n8k16_bf16" in cuh_txt
    assert "bf16_indexed_moe_grouped_tc_kernel" in cu_txt
    # Confirm dynamic wk[k] indexing in moe_weighted_combine_bf16_kernel was eliminated
    assert "__ffs(static_cast<int>(rem))" not in cuh_txt


# ---------------------------------------------------------------------------
# GPU Parity, Hit Counter, Non-Overwrite & CUDA Graph Replay Tests
# ---------------------------------------------------------------------------


def _fp32_reference_bf16_indexed(
    x,
    slot_ids,
    weight,
    *,
    top_k: int = 1,
    token_indices=None,
    use_pairs_as_tokens: bool = False,
):
    import torch  # noqa: PLC0415

    p_len = int(slot_ids.shape[0])
    e_s, n_out, _ = weight.shape
    m_in = int(x.shape[0])
    out = torch.zeros((p_len, n_out), dtype=torch.bfloat16, device=x.device)
    x_f = x.float()
    w_f = weight.float()
    for p in range(p_len):
        s = int(slot_ids[p].item())
        if s < 0 or s >= e_s:
            continue
        if use_pairs_as_tokens:
            tok = p
        elif token_indices is not None:
            tok = int(token_indices[p].item())
        else:
            tok = p // top_k
        if tok < 0 or tok >= m_in:
            continue
        out[p] = (x_f[tok] @ w_f[s].t()).to(torch.bfloat16)
    return out


def _assert_bf16_close(actual, ref, *, label: str = "") -> None:
    import torch  # noqa: PLC0415

    assert actual.shape == ref.shape, f"{label}: shape mismatch"
    assert actual.dtype == ref.dtype == torch.bfloat16
    assert torch.isfinite(actual).all(), f"{label}: non-finite in actual"
    diff = (actual.float() - ref.float()).abs()
    denom = ref.float().abs().clamp_min(1e-3)
    max_abs = float(diff.max().item())
    # BF16 rounding tolerance (FP32 accumulators differ only by summation order -> <= 1-2 ULP)
    assert torch.allclose(actual.float(), ref.float(), rtol=2e-2, atol=2e-2), (
        f"{label}: max_abs={max_abs:.5g}, max_rel={float((diff / denom).max().item()):.5g}"
    )


@_SKIP_GPU
@pytest.mark.parametrize(
    ("e_s", "n_out", "k_in", "p_len", "top_k"),
    [
        # Gemma4 W13 & W2 across P=24 (MT1), P=192 (MT2), P=384 (MT4), P=768 (grouped MT4)
        (4, 1408, 2816, 24, 8),
        (4, 2816, 704, 24, 8),
        (4, 1408, 2816, 192, 8),
        (4, 2816, 704, 192, 8),
        (4, 1408, 2816, 384, 8),
        (4, 2816, 704, 384, 8),
        (4, 1408, 2816, 768, 8),
        (4, 2816, 704, 768, 8),
        # Qwen4 W13 & W2
        (4, 1024, 2048, 192, 8),
        (4, 2048, 512, 384, 8),
        # Small E_s (4x1 tile), odd K32 (K=32, K=96), non-multiple-of-16 N, large E_s (>16 grouped)
        (1, 37, 96, 64, 4),
        (2, 100, 32, 96, 4),
        (20, 64, 512, 160, 4),
        # K % 8 == 0, K % 32 != 0 safe fallback (NO OOB!)
        (4, 128, 40, 24, 4),
        (4, 128, 40, 96, 4),
        (4, 77, 40, 192, 8),
        # K % 8 != 0 scalar fallback
        (4, 64, 35, 48, 4),
    ],
)
def test_w122_bf16_super_tc_parity_and_fallbacks_gpu(
    e_s: int, n_out: int, k_in: int, p_len: int, top_k: int
) -> None:
    """Parity vs FP32 reference across TC geometries, prebuilt/direct, and K%32!=0 fallbacks."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_moe_build_groups,
    )

    torch.manual_seed(1220 + e_s * 17 + k_in + p_len)
    dev = torch.device("cuda:0")
    m_in = p_len // top_k
    x = (torch.randn((m_in, k_in), dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    w = (torch.randn((e_s, n_out, k_in), dtype=torch.bfloat16, device=dev) * 0.12).contiguous()

    # Mix of invalid (-1) and active slots (stress multi-pass when P is large)
    slots = torch.full((p_len,), -1, dtype=torch.int32, device=dev)
    hit_mask = torch.rand((p_len,), device=dev) < 0.35
    if not hit_mask.any():
        hit_mask[0] = True
    slots[hit_mask] = torch.randint(
        0, e_s, (int(hit_mask.sum().item()),), dtype=torch.int32, device=dev
    )
    expected_hits = int((slots >= 0).sum().item())

    ref = _fp32_reference_bf16_indexed(x, slots, w, top_k=top_k)

    # 1. Direct call (no prebuilt_groups) + hit_counter
    hc_direct = torch.zeros((1,), dtype=torch.int32, device=dev)
    y_direct = bf16_indexed_moe_gemm(x, slots, w, top_k=top_k, hit_counter=hc_direct)
    _assert_bf16_close(y_direct, ref, label=f"direct E={e_s} N={n_out} K={k_in} P={p_len}")
    assert int(hc_direct.item()) == expected_hits
    inv = slots < 0
    if inv.any():
        assert torch.all(y_direct[inv] == 0)

    # 2. Prebuilt groups (build_groups owns hit_counter exclusively; gemm receives hit_counter=None)
    hc_pre = torch.zeros((1,), dtype=torch.int32, device=dev)
    prebuilt = escape_int6_moe_build_groups(
        slots, e_s, top_k=top_k, num_tokens=m_in, hit_counter=hc_pre
    )
    y_pre = bf16_indexed_moe_gemm(x, slots, w, top_k=top_k, prebuilt_groups=prebuilt)
    _assert_bf16_close(y_pre, ref, label=f"prebuilt E={e_s} N={n_out} K={k_in} P={p_len}")
    assert int(hc_pre.item()) == expected_hits
    if inv.any():
        assert torch.all(y_pre[inv] == 0)

    # 3. Direct + prebuilt with hit_counter passed to gemm (prebuilt not discarded, single count)
    prebuilt_no_hc = escape_int6_moe_build_groups(slots, e_s, top_k=top_k, num_tokens=m_in)
    hc_gemm = torch.zeros((1,), dtype=torch.int32, device=dev)
    y_pre_hc = bf16_indexed_moe_gemm(
        x, slots, w, top_k=top_k, hit_counter=hc_gemm, prebuilt_groups=prebuilt_no_hc
    )
    assert torch.equal(y_pre_hc, y_pre)
    assert int(hc_gemm.item()) == expected_hits

    # 4. use_pairs_as_tokens=True consistency (both with and without prebuilt_groups)
    x_pairs = (torch.randn((p_len, k_in), dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    ref_w2 = _fp32_reference_bf16_indexed(x_pairs, slots, w, top_k=top_k, use_pairs_as_tokens=True)
    y_w2_direct = bf16_indexed_moe_gemm(x_pairs, slots, w, top_k=top_k, use_pairs_as_tokens=True)
    y_w2_pre = bf16_indexed_moe_gemm(
        x_pairs, slots, w, top_k=top_k, prebuilt_groups=prebuilt, use_pairs_as_tokens=True
    )
    _assert_bf16_close(y_w2_direct, ref_w2, label=f"w2_direct K={k_in} P={p_len}")
    _assert_bf16_close(y_w2_pre, ref_w2, label=f"w2_pre K={k_in} P={p_len}")


@_SKIP_GPU
def test_w122_skip_invalid_zero_non_overwrite_gpu() -> None:
    """`skip_invalid_zero=True` must leave invalid/backbone rows completely untouched."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_moe_build_groups,
    )

    torch.manual_seed(1221)
    dev = torch.device("cuda:0")
    e_s, n_out, k_in, top_k = 4, 1408, 2816, 8
    w = (torch.randn((e_s, n_out, k_in), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    sentinel = torch.tensor(13.5, dtype=torch.bfloat16, device=dev)

    for p_len in (24, 192, 384, 768):
        m_in = p_len // top_k
        x = (torch.randn((m_in, k_in), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
        slots = torch.full((p_len,), -1, dtype=torch.int32, device=dev)
        slots[::7] = torch.arange(slots[::7].numel(), device=dev, dtype=torch.int32) % e_s
        inv = slots < 0
        val = ~inv
        ref = _fp32_reference_bf16_indexed(x, slots, w, top_k=top_k)

        # Direct path
        out_direct = torch.full((p_len, n_out), sentinel, dtype=torch.bfloat16, device=dev)
        bf16_indexed_moe_gemm(x, slots, w, top_k=top_k, out=out_direct, skip_invalid_zero=True)
        assert torch.all(out_direct[inv] == sentinel)
        _assert_bf16_close(out_direct[val], ref[val], label=f"skip_zero_direct P={p_len}")

        # Prebuilt path
        prebuilt = escape_int6_moe_build_groups(slots, e_s, top_k=top_k, num_tokens=m_in)
        out_pre = torch.full((p_len, n_out), sentinel, dtype=torch.bfloat16, device=dev)
        bf16_indexed_moe_gemm(
            x,
            slots,
            w,
            top_k=top_k,
            out=out_pre,
            skip_invalid_zero=True,
            prebuilt_groups=prebuilt,
        )
        assert torch.all(out_pre[inv] == sentinel)
        _assert_bf16_close(out_pre[val], ref[val], label=f"skip_zero_pre P={p_len}")


@_SKIP_GPU
@pytest.mark.parametrize("p_len", [24, 192, 384])
def test_w122_cudagraph_route_mutated_replay_gpu(p_len: int) -> None:
    """CUDA Graph capture + route-mutated replay across zero-hit, all-hit, mixed, and EP-masked."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_moe_build_groups,
        moe_gated_act,
        moe_weighted_combine,
    )

    torch.manual_seed(1222 + p_len)
    dev = torch.device("cuda:0")
    e_s, hidden, inter, top_k = 4, 512, 256, 8
    m_in = p_len // top_k

    sw13 = (
        torch.randn((e_s, 2 * inter, hidden), dtype=torch.bfloat16, device=dev) * 0.1
    ).contiguous()
    sw2 = (torch.randn((e_s, hidden, inter), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()

    # Static buffers for CUDA Graph capture
    x_buf = (torch.randn((m_in, hidden), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    b_slots_buf = torch.full((p_len,), -1, dtype=torch.int32, device=dev)
    s_slots_buf = torch.full((p_len,), -1, dtype=torch.int32, device=dev)
    eff_w_buf = torch.full((p_len,), 1.0 / top_k, dtype=torch.float32, device=dev)
    gu_buf = torch.empty((p_len, 2 * inter), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((p_len, hidden), dtype=torch.bfloat16, device=dev)
    hit_buf = torch.zeros((1,), dtype=torch.int32, device=dev)
    backbone_sentinel = torch.tensor(3.25, dtype=torch.bfloat16, device=dev)
    use_prebuilt = p_len >= 33

    def _run_step():
        # Populate sentinel on shared buffers to prove skip_invalid_zero preserves non-super rows
        gu_buf.fill_(backbone_sentinel)
        out_buf.fill_(backbone_sentinel)
        if use_prebuilt:
            s_pre = escape_int6_moe_build_groups(
                s_slots_buf, e_s, top_k=top_k, num_tokens=m_in, hit_counter=hit_buf
            )
            bf16_indexed_moe_gemm(
                x_buf,
                s_slots_buf,
                sw13,
                top_k=top_k,
                hit_counter=None,
                out=gu_buf,
                skip_invalid_zero=True,
                prebuilt_groups=s_pre,
            )
            act = moe_gated_act(gu_buf, "gelu_tanh")
            bf16_indexed_moe_gemm(
                act,
                s_slots_buf,
                sw2,
                top_k=1,
                out=out_buf,
                skip_invalid_zero=True,
                prebuilt_groups=s_pre,
                use_pairs_as_tokens=True,
            )
        else:
            bf16_indexed_moe_gemm(
                x_buf,
                s_slots_buf,
                sw13,
                top_k=top_k,
                hit_counter=hit_buf,
                out=gu_buf,
                skip_invalid_zero=True,
            )
            act = moe_gated_act(gu_buf, "gelu_tanh")
            bf16_indexed_moe_gemm(
                act,
                s_slots_buf,
                sw2,
                top_k=1,
                out=out_buf,
                skip_invalid_zero=True,
                use_pairs_as_tokens=True,
            )
        return moe_weighted_combine(
            out_buf,
            None,
            eff_w_buf,
            top_k,
            backbone_slots=b_slots_buf,
            super_slots=s_slots_buf,
        )

    # Warmup on mixed route before graph capture
    s_slots_buf[::5] = 0
    for _ in range(3):
        _ = _run_step()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = _run_step()
    torch.cuda.synchronize()

    # Replay 4 mutated regimes through the exact same captured graph:
    # 1) zero Super hits (all backbone)
    # 2) all Super hits (100% Super -> hot multi-pass m_e up to 96!)
    # 3) mixed backbone + Super hits
    # 4) all-masked EP rank batch (both backbone & super == -1)
    regimes = [
        (
            "zero_super",
            torch.zeros((p_len,), dtype=torch.int32, device=dev),
            torch.full((p_len,), -1, dtype=torch.int32, device=dev),
        ),
        (
            "all_super",
            torch.full((p_len,), -1, dtype=torch.int32, device=dev),
            (torch.arange(p_len, dtype=torch.int32, device=dev) % e_s),
        ),
        (
            "mixed",
            torch.where(
                (torch.arange(p_len, device=dev) % 4) == 0,
                torch.full((p_len,), -1, dtype=torch.int32, device=dev),
                torch.zeros((p_len,), dtype=torch.int32, device=dev),
            ),
            torch.where(
                (torch.arange(p_len, device=dev) % 4) == 0,
                (torch.arange(p_len, dtype=torch.int32, device=dev) // 4) % e_s,
                torch.full((p_len,), -1, dtype=torch.int32, device=dev),
            ),
        ),
        (
            "ep_all_masked",
            torch.full((p_len,), -1, dtype=torch.int32, device=dev),
            torch.full((p_len,), -1, dtype=torch.int32, device=dev),
        ),
    ]

    for name, b_sl, s_sl in regimes:
        b_slots_buf.copy_(b_sl)
        s_slots_buf.copy_(s_sl)
        hit_buf.zero_()
        g.replay()
        torch.cuda.synchronize()

        expected_hits = int((s_sl >= 0).sum().item())
        assert int(hit_buf.item()) == expected_hits, f"{name} (P={p_len}): hit_counter mismatch"

        inv_s = s_sl < 0
        if inv_s.any():
            assert torch.all(gu_buf[inv_s] == backbone_sentinel), f"{name}: gu sentinel clobbered"
            assert torch.all(out_buf[inv_s] == backbone_sentinel), f"{name}: out sentinel clobbered"

        if name == "ep_all_masked":
            assert torch.isfinite(y_graph).all()
            assert torch.all(y_graph == 0), f"{name}: EP all-masked must combine to exact 0"
        else:
            # Verify valid super rows against FP32 reference
            ref_gu = _fp32_reference_bf16_indexed(x_buf, s_sl, sw13, top_k=top_k)
            val_s = s_sl >= 0
            if val_s.any():
                _assert_bf16_close(gu_buf[val_s], ref_gu[val_s], label=f"cg_gu_{name}_P{p_len}")
                ref_act = moe_gated_act(ref_gu, "gelu_tanh")
                ref_w2 = _fp32_reference_bf16_indexed(
                    ref_act, s_sl, sw2, top_k=1, use_pairs_as_tokens=True
                )
                _assert_bf16_close(out_buf[val_s], ref_w2[val_s], label=f"cg_w2_{name}_P{p_len}")
            assert torch.isfinite(y_graph).all(), f"{name}: non-finite in combined output"
