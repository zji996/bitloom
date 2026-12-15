"""Unit tests for eval/gate1_ppl_kl.py (CPU NumPy core + optional PyTorch/CUDA parity)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from bitloom_packer.analyzers.entropy import simulate_nvfp4_e2m1, sweep_escape_int6
from bitloom_packer.encoders.escape_int6 import dequantize_escape_int6, quantize_escape_int6
from bitloom_packer.transforms.sinq import sinq_normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.gate1_ppl_kl import (  # noqa: E402
    BUILTIN_EVAL_SAMPLES,
    DEFAULT_SKIP_PATTERNS,
    LayerQuantSummary,
    _rowwise_quantile_torch,
    _sanitize_for_json,
    aggregate_layer_stats,
    build_arg_parser,
    build_scheme_specs,
    compute_logits_metrics_np,
    evaluate_model_against_teacher,
    evaluate_schemes_on_model,
    fake_quant_escape_int6_np,
    fake_quant_escape_int6_torch,
    fake_quant_nvfp4_np,
    fake_quant_nvfp4_torch,
    fake_quant_rtn_int6_np,
    fake_quant_rtn_int6_torch,
    format_markdown_report,
    load_eval_samples,
    should_skip_module,
    sinq_normalize_np,
    sinq_normalize_torch,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_imbalanced_laplace(
    seed: int = 42,
    shape: tuple[int, int] = (128, 192),
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.laplace(scale=1.0 / math.sqrt(2.0), size=shape).astype(np.float32)
    row_mult = rng.lognormal(mean=0.0, sigma=0.4, size=(shape[0], 1)).astype(np.float32)
    col_mult = rng.lognormal(mean=0.0, sigma=0.4, size=(1, shape[1])).astype(np.float32)
    return (base * row_mult * col_mult).astype(np.float32)


# ---------------------------------------------------------------------------
# Pure NumPy Reference & bitloom_packer Consistency Tests (always run in CPU .venv)
# ---------------------------------------------------------------------------


def test_sinq_np_matches_bitloom_packer_exactly() -> None:
    w = _make_imbalanced_laplace(seed=7, shape=(96, 144))
    # Include a degenerate all-zero row and all-zero column to test eps guard.
    w[3, :] = 0.0
    w[:, 11] = 0.0

    ref = sinq_normalize(w, num_iters=8, eps=1e-6)
    got = sinq_normalize_np(w, num_iters=8, eps=1e-6)

    np.testing.assert_allclose(got.normalized, ref.normalized, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got.row_scales, ref.row_scales, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got.col_scales, ref.col_scales, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("use_sinq", [True, False])
@pytest.mark.parametrize("logical_bits", [6, 7])
@pytest.mark.parametrize("escape_target", [0.0, 0.12, 0.15, 0.18])
def test_fake_quant_escape_int6_np_matches_bitloom_packer(
    use_sinq: bool,
    logical_bits: int,
    escape_target: float,
) -> None:
    w = _make_imbalanced_laplace(seed=13, shape=(64, 96))
    got = fake_quant_escape_int6_np(
        w,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=use_sinq,
        sinq_iters=8,
    )
    sweep_pt = sweep_escape_int6(
        w,
        escape_targets=(escape_target,),
        logical_bits=logical_bits,
        use_sinq=use_sinq,
        sinq_iters=8,
    )[0]

    assert math.isclose(got.stats.sqnr_db, sweep_pt.sqnr_db, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(
        got.stats.effective_bpw_esc8, sweep_pt.effective_bpw_esc8, rel_tol=1e-7, abs_tol=1e-7
    )
    assert math.isclose(
        got.stats.effective_bpw_esc6, sweep_pt.effective_bpw_esc6, rel_tol=1e-7, abs_tol=1e-7
    )
    assert math.isclose(
        got.stats.escape_rate, sweep_pt.actual_escape_rate, rel_tol=1e-7, abs_tol=1e-7
    )

    # Also cross-check bit-exact dequantized reconstruction from quantize_escape_int6
    # (legacy uniform-quantile mode matching sweep_escape_int6 / fake_quant_escape_int6_np).
    enc = quantize_escape_int6(
        w,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=use_sinq,
        sinq_iters=8,
        rd_waterfill=False,
    )
    ref_recon = dequantize_escape_int6(enc)
    np.testing.assert_allclose(got.reconstructed, ref_recon, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [(64, 128), (65, 133)])
def test_fake_quant_nvfp4_np_matches_bitloom_packer(shape: tuple[int, int]) -> None:
    w = _make_imbalanced_laplace(seed=21, shape=shape)
    w[0, :] = 0.0

    ref_sqnr, ref_bpw = simulate_nvfp4_e2m1(w, group_size=16)
    got = fake_quant_nvfp4_np(w, group_size=16)

    assert got.reconstructed.shape == shape
    assert math.isclose(got.stats.sqnr_db, ref_sqnr, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(got.stats.effective_bpw_esc8, ref_bpw, rel_tol=1e-9)
    assert math.isclose(got.stats.effective_bpw_esc6, ref_bpw, rel_tol=1e-9)
    assert got.stats.escape_rate == 0.0


def test_fake_quant_rtn_int6_np_properties() -> None:
    w = _make_imbalanced_laplace(seed=99, shape=(128, 256))
    w[5, :] = 0.0

    rtn = fake_quant_rtn_int6_np(w, bits=6)
    nvfp4 = fake_quant_nvfp4_np(w, group_size=16)

    assert rtn.reconstructed.shape == w.shape
    np.testing.assert_array_equal(rtn.reconstructed[5, :], np.zeros(256, dtype=np.float32))
    assert math.isclose(rtn.stats.effective_bpw_esc8, 6.0 + 16.0 / 256.0, rel_tol=1e-9)
    assert rtn.stats.effective_bpw_esc6 == rtn.stats.effective_bpw_esc8
    assert rtn.stats.escape_rate == 0.0
    # Per-channel INT6 (6.06 bpw) should clearly exceed NVFP4 E2M1 (4.5 bpw) SQNR on Laplace.
    assert rtn.stats.sqnr_db > nvfp4.stats.sqnr_db


def test_compute_logits_metrics_np_exactness() -> None:
    rng = np.random.default_rng(123)
    teacher = rng.standard_normal((64, 50)).astype(np.float32) * 2.0
    targets = rng.integers(0, 50, size=(64,), dtype=np.int64)

    same = compute_logits_metrics_np(teacher, teacher, targets)
    assert math.isclose(same["kl_mean"], 0.0, abs_tol=1e-12)
    assert math.isclose(same["kl_p95"], 0.0, abs_tol=1e-12)
    assert same["top1_match_rate"] == 1.0
    assert same["ppl"] > 1.0

    perturbed = teacher + rng.normal(scale=0.35, size=teacher.shape).astype(np.float32)
    diff = compute_logits_metrics_np(teacher, perturbed, targets)
    assert diff["kl_mean"] > 0.0
    assert diff["kl_p95"] >= diff["kl_mean"]
    assert 0.0 <= diff["top1_match_rate"] <= 1.0


def test_skip_patterns_and_scheme_builder() -> None:
    assert should_skip_module("lm_head", DEFAULT_SKIP_PATTERNS)
    assert should_skip_module("model.embed_tokens", DEFAULT_SKIP_PATTERNS)
    assert should_skip_module("model.visual.blocks.0.attn.qkv", DEFAULT_SKIP_PATTERNS)
    assert should_skip_module("vision_tower.merger.linear_fc1", DEFAULT_SKIP_PATTERNS)
    assert not should_skip_module(
        "model.language_model.layers.0.self_attn.q_proj", DEFAULT_SKIP_PATTERNS
    )
    assert should_skip_module("model.layers.0.mlp.gate_proj", ("*.mlp.*",))

    default_specs = build_scheme_specs()
    assert [s.name for s in default_specs] == [
        "bf16",
        "nvfp4_e2m1_g16",
        "rtn_int6",
        "escape_int6_t0.12_sinq",
        "escape_int6_t0.15_sinq",
        "escape_int6_t0.18_sinq",
    ]

    ablated = build_scheme_specs(escape_targets=(0.15,), logical_bits=(6, 7), ablate_no_sinq=True)
    assert [s.name for s in ablated] == [
        "bf16",
        "nvfp4_e2m1_g16",
        "rtn_int6",
        "escape_int6_t0.15_sinq",
        "escape_int6_t0.15_nosinq",
        "escape_int7_t0.15_sinq",
        "escape_int7_t0.15_nosinq",
    ]

    filtered = build_scheme_specs(escape_targets=(0.15,), include_schemes=("nvfp4",))
    assert [s.name for s in filtered] == ["bf16", "nvfp4_e2m1_g16"]


def test_aggregate_layer_stats_and_reporting(tmp_path: Path) -> None:
    layers = [
        LayerQuantSummary("l0", (64, 64), 4096, 24.0, 5.1, 4.8, 0.14, 0.0),
        LayerQuantSummary("l1", (128, 64), 8192, 27.0, 5.4, 5.1, 0.17, 0.0),
    ]
    agg = aggregate_layer_stats(layers)
    assert math.isclose(agg["avg_sqnr_db"], (24.0 * 1 + 27.0 * 2) / 3.0, rel_tol=1e-9)
    assert math.isclose(agg["avg_bpw_esc8"], (5.1 * 1 + 5.4 * 2) / 3.0, rel_tol=1e-9)
    assert math.isclose(agg["avg_bpw_esc6"], (4.8 * 1 + 5.1 * 2) / 3.0, rel_tol=1e-9)
    assert math.isclose(agg["avg_escape_rate"], (0.14 * 1 + 0.17 * 2) / 3.0, rel_tol=1e-9)

    # All-inf layers (e.g. bf16) produce inf SQNR; strict JSON sanitizer converts inf -> None.
    inf_agg = aggregate_layer_stats(
        [LayerQuantSummary("l0", (64, 64), 4096, float("inf"), 16.0, 16.0, 0.0, 0.0)]
    )
    assert math.isinf(inf_agg["avg_sqnr_db"])

    report = {
        "metadata": {
            "model": "Qwen/Qwen3.5-0.8B",
            "model_class": "Qwen3_5ForConditionalGeneration",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "corpus_source": "builtin_multi_domain",
            "skip_patterns": list(DEFAULT_SKIP_PATTERNS),
            "total_model_params": 800_000_000,
            "quantized_params": 600_000_000,
            "quantized_layers": 168,
            "skipped_linear_layers": 12,
            "eval_tokens": 3000,
            "eval_samples": 10,
        },
        "results": [
            {
                "scheme": "bf16",
                "ppl": 8.5,
                "delta_ppl": 0.0,
                "kl_mean": 0.0,
                "kl_p95": 0.0,
                "top1_match_rate": 1.0,
                "avg_sqnr_db": float("inf"),
                "avg_bpw_esc8": 16.0,
                "avg_bpw_esc6": 16.0,
                "avg_escape_rate": 0.0,
            }
        ],
    }
    serialized = json.dumps(_sanitize_for_json(report), allow_nan=False)
    assert json.loads(serialized)["results"][0]["avg_sqnr_db"] is None

    md = format_markdown_report(report)
    assert "| `bf16` |" in md
    assert "∞" in md

    # Built-in corpus invariants & custom text-file loader.
    assert len(BUILTIN_EVAL_SAMPLES) >= 8
    domains = {s.domain for s in BUILTIN_EVAL_SAMPLES}
    assert {"python_code", "json_tool_call", "math_reasoning", "tech_zh", "tech_en"} <= domains
    for sample in BUILTIN_EVAL_SAMPLES:
        if sample.domain == "json_tool_call":
            json.loads(sample.text)

    custom_file = tmp_path / "corpus.txt"
    custom_file.write_text("First paragraph text.\n\nSecond paragraph text.\n", encoding="utf-8")
    loaded = load_eval_samples(custom_file)
    assert len(loaded) == 2
    assert loaded[0].text == "First paragraph text."


# ---------------------------------------------------------------------------
# Optional PyTorch / CUDA Parity & End-to-End Pipeline Tests
# ---------------------------------------------------------------------------


def _torch_devices() -> list[str]:
    if not HAS_TORCH:
        return []
    import torch  # type: ignore[import-not-found]

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
@pytest.mark.parametrize("device_str", _torch_devices() or ["cpu"])
def test_torch_fake_quant_matches_numpy_reference(device_str: str) -> None:
    import torch  # type: ignore[import-not-found]

    device = torch.device(device_str)
    w_np = _make_imbalanced_laplace(seed=314, shape=(128, 197))
    w_np[4, :] = 0.0
    w_np[:, 9] = 0.0
    w_t = torch.from_numpy(w_np).to(device=device)

    # 1. SINQ parity
    sinq_np = sinq_normalize_np(w_np, num_iters=8)
    sinq_t = sinq_normalize_torch(w_t, num_iters=8)
    np.testing.assert_allclose(
        sinq_t.normalized.cpu().numpy(), sinq_np.normalized, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        sinq_t.row_scales.cpu().numpy(), sinq_np.row_scales, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        sinq_t.col_scales.cpu().numpy(), sinq_np.col_scales, rtol=1e-4, atol=1e-4
    )

    # 2. escape_int6 parity (both SINQ & no-SINQ, INT6 & INT7, target=0.0 & 0.15)
    for use_sinq in (True, False):
        for logical_bits in (6, 7):
            for target in (0.0, 0.15):
                res_np = fake_quant_escape_int6_np(
                    w_np,
                    logical_bits=logical_bits,
                    escape_target=target,
                    use_sinq=use_sinq,
                )
                res_t = fake_quant_escape_int6_torch(
                    w_t,
                    logical_bits=logical_bits,
                    escape_target=target,
                    use_sinq=use_sinq,
                )
                np.testing.assert_allclose(
                    res_t.reconstructed.cpu().numpy(),
                    res_np.reconstructed,
                    rtol=1e-4,
                    atol=1e-4,
                )
                assert math.isclose(res_t.stats.sqnr_db, res_np.stats.sqnr_db, abs_tol=1e-2)
                assert math.isclose(
                    res_t.stats.effective_bpw_esc8, res_np.stats.effective_bpw_esc8, abs_tol=1e-3
                )
                assert math.isclose(
                    res_t.stats.effective_bpw_esc6, res_np.stats.effective_bpw_esc6, abs_tol=1e-3
                )
                assert math.isclose(res_t.stats.escape_rate, res_np.stats.escape_rate, abs_tol=1e-3)

    # 3. NVFP4 parity (including non-multiple-of-16 width & forced row chunking)
    nv_np = fake_quant_nvfp4_np(w_np, group_size=16)
    nv_t = fake_quant_nvfp4_torch(w_t, group_size=16, max_chunk_elements=4096)
    np.testing.assert_allclose(
        nv_t.reconstructed.cpu().numpy(), nv_np.reconstructed, rtol=1e-5, atol=1e-5
    )
    assert math.isclose(nv_t.stats.sqnr_db, nv_np.stats.sqnr_db, abs_tol=1e-4)

    # 4. RTN INT6 parity
    rtn_np = fake_quant_rtn_int6_np(w_np, bits=6)
    rtn_t = fake_quant_rtn_int6_torch(w_t, bits=6)
    np.testing.assert_allclose(
        rtn_t.reconstructed.cpu().numpy(), rtn_np.reconstructed, rtol=1e-5, atol=1e-5
    )
    assert math.isclose(rtn_t.stats.sqnr_db, rtn_np.stats.sqnr_db, abs_tol=1e-4)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
def test_rowwise_quantile_chunking_and_fallback() -> None:
    import torch  # type: ignore[import-not-found]
    from bitloom_kernels.quantize import (
        compute_escape_step_sizes_torch,
        online_pack_escape_int6,
        sinq_normalize_torch,
    )

    rng = np.random.default_rng(55)
    # Odd width (129) ensures linear interpolation sits strictly between order statistics,
    # catching any non-interpolated kthvalue divergence.
    x_np = np.abs(rng.laplace(size=(64, 129)).astype(np.float32))
    x_t = torch.from_numpy(x_np)
    ref = np.quantile(x_np, 0.85, axis=1).astype(np.float32)

    chunked = _rowwise_quantile_torch(x_t, 0.85, max_chunk_elements=1024).numpy()
    fallback = _rowwise_quantile_torch(x_t, 0.85, max_chunk_elements=64).numpy()

    np.testing.assert_allclose(chunked, ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fallback, ref, rtol=1e-5, atol=1e-5)

    # Verify compute_escape_step_sizes_torch matches NumPy linear-interpolation step sizes (<1e-5)
    q_max = 63
    escape_target = 0.18
    row_max = np.max(x_np, axis=1)
    min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)
    q_val_np = np.quantile(x_np, 1.0 - escape_target, axis=1).astype(np.float32)
    ref_step = np.maximum(np.where(q_val_np > 0, q_val_np / 7.5, min_step), min_step)

    step_t = compute_escape_step_sizes_torch(x_t, q_max, escape_target).numpy()
    np.testing.assert_allclose(step_t, ref_step, rtol=1e-5, atol=1e-5)

    # Verify online_pack_escape_int6 fused_row_scale aligns with NumPy quantize_escape_int6
    # (legacy uniform-quantile mode used by fast online packing).
    w_np = _make_imbalanced_laplace(seed=88, shape=(64, 130))
    enc_np = quantize_escape_int6(
        w_np,
        logical_bits=7,
        escape_target=escape_target,
        use_sinq=True,
        sinq_iters=8,
        k_group=128,
        rd_waterfill=False,
    )
    packed_t, input_scale_t = online_pack_escape_int6(
        torch.from_numpy(w_np),
        logical_bits=7,
        escape_target=escape_target,
        use_sinq=True,
        sinq_iters=8,
        k_group=128,
    )
    np.testing.assert_allclose(
        packed_t.row_scale.numpy(),
        enc_np.row_scales * enc_np.step_sizes,
        rtol=1e-5,
        atol=1e-5,
    )
    assert input_scale_t is not None
    # Verify SinqResultTorch supports both tuple unpacking and attribute access
    norm_u, r_u, c_u = sinq_normalize_torch(torch.from_numpy(w_np), num_iters=8)
    sinq_res = sinq_normalize_torch(torch.from_numpy(w_np), num_iters=8)
    assert torch.equal(norm_u, sinq_res.normalized)
    assert torch.equal(r_u, sinq_res.row_scales)
    assert torch.equal(c_u, sinq_res.col_scales)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
def test_end_to_end_synthetic_multimodal_model_pipeline() -> None:
    from types import SimpleNamespace

    import torch  # type: ignore[import-not-found]

    torch.manual_seed(0)

    class TinyMultimodalLM(torch.nn.Module):
        def __init__(self, vocab: int = 48, dim: int = 64) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab, dim)
            self.visual = torch.nn.Sequential(torch.nn.Linear(dim, dim, bias=False))
            self.language_model = torch.nn.Sequential(
                torch.nn.Linear(dim, dim * 2, bias=False),
                torch.nn.SiLU(),
                torch.nn.Linear(dim * 2, dim, bias=False),
            )
            self.lm_head = torch.nn.Linear(dim, vocab, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.embed_tokens

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
            del use_cache
            x = self.embed_tokens(input_ids)
            x = x + self.language_model(x)
            return SimpleNamespace(logits=self.lm_head(x))

    model = TinyMultimodalLM().eval()
    orig_visual = model.visual[0].weight.detach().clone()
    orig_lm_head = model.lm_head.weight.detach().clone()
    orig_lang0 = model.language_model[0].weight.detach().clone()

    samples = [
        {"domain": "test", "title": "s0", "input_ids": torch.randint(0, 48, (1, 20))},
        {"domain": "test", "title": "s1", "input_ids": torch.randint(0, 48, (1, 16))},
    ]
    schemes = build_scheme_specs(escape_targets=(0.15,), ablate_no_sinq=True)

    report = evaluate_schemes_on_model(
        model,
        samples,
        schemes,
        kl_chunk_tokens=7,
        save_layer_stats=True,
        model_name="tiny_synthetic_mm",
        device_label="cpu",
        dtype_label="float32",
        verbose=False,
    )

    # Skipped layers & restored weights check.
    assert report["metadata"]["quantized_layers"] == 2
    assert report["metadata"]["skipped_linear_layers"] == 2
    assert report["metadata"]["eval_tokens"] == (20 - 1) + (16 - 1)
    torch.testing.assert_close(model.visual[0].weight, orig_visual)
    torch.testing.assert_close(model.lm_head.weight, orig_lm_head)
    torch.testing.assert_close(model.language_model[0].weight, orig_lang0)

    by_scheme = {r["scheme"]: r for r in report["results"]}
    assert set(by_scheme) == {
        "bf16",
        "nvfp4_e2m1_g16",
        "rtn_int6",
        "escape_int6_t0.15_sinq",
        "escape_int6_t0.15_nosinq",
    }
    bf16 = by_scheme["bf16"]
    assert bf16["delta_ppl"] == 0.0
    assert bf16["kl_mean"] == 0.0
    assert bf16["kl_p95"] == 0.0
    assert bf16["top1_match_rate"] == 1.0
    assert math.isinf(bf16["avg_sqnr_db"])

    for name in ("nvfp4_e2m1_g16", "rtn_int6", "escape_int6_t0.15_sinq"):
        row = by_scheme[name]
        assert row["kl_mean"] >= 0.0
        assert row["kl_p95"] >= row["kl_mean"] - 1e-12
        assert 0.0 <= row["top1_match_rate"] <= 1.0
        assert row["avg_sqnr_db"] > 10.0
        assert len(row["layer_stats"]) == 2


def test_cli_arg_parser_defaults() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["--model", "Qwen/Qwen3.5-0.8B"])
    assert args.model == "Qwen/Qwen3.5-0.8B"
    assert args.device == "cuda:0"
    assert args.dtype == "bfloat16"
    assert args.escape_targets == "0.12,0.15,0.18"
    assert args.ablate_no_sinq is False
    assert "visual" in args.skip_patterns


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
def test_torch_chunked_kl_ppl_matches_numpy_reference() -> None:
    from types import SimpleNamespace

    import torch  # type: ignore[import-not-found]

    rng = np.random.default_rng(77)
    t_logits = rng.standard_normal((1, 25, 40)).astype(np.float32) * 1.5
    s_logits = t_logits + rng.normal(scale=0.3, size=t_logits.shape).astype(np.float32)
    ids = rng.integers(0, 40, size=(1, 25), dtype=np.int64)

    class FixedLogitsModel(torch.nn.Module):
        def __init__(self, logits: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("_logits", torch.from_numpy(logits))
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
            del input_ids, use_cache
            return SimpleNamespace(logits=self._logits)

    samples = [{"domain": "test", "title": "s0", "input_ids": torch.from_numpy(ids)}]
    teacher_metrics, cache = evaluate_model_against_teacher(
        FixedLogitsModel(t_logits), samples, kl_chunk_tokens=6
    )
    student_metrics, _ = evaluate_model_against_teacher(
        FixedLogitsModel(s_logits), samples, teacher_logits_cache=cache, kl_chunk_tokens=6
    )

    ref_teacher = compute_logits_metrics_np(t_logits[0, :-1], t_logits[0, :-1], ids[0, 1:])
    ref_student = compute_logits_metrics_np(t_logits[0, :-1], s_logits[0, :-1], ids[0, 1:])

    assert math.isclose(float(teacher_metrics["ppl"]), ref_teacher["ppl"], rel_tol=1e-5)
    assert math.isclose(float(student_metrics["ppl"]), ref_student["ppl"], rel_tol=1e-5)
    assert math.isclose(float(student_metrics["kl_mean"]), ref_student["kl_mean"], abs_tol=1e-5)
    assert math.isclose(float(student_metrics["kl_p95"]), ref_student["kl_p95"], abs_tol=1e-5)
    assert math.isclose(
        float(student_metrics["top1_match_rate"]), ref_student["top1_match_rate"], abs_tol=1e-9
    )
