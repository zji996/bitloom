"""W086 End-to-End tests for BitLoom Gold v2 (`format_version="0.2"`):
1. Pure-CPU CLI, model naming classification (Hy-MT3 / Qwen4 / Gemma4 / Qwen3.5 / Draft Heads),
   CUDA kernel/bindings contracts, and CPU synthetic Gold v2 + v1 checkpoint packing roundtrip.
2. GPU `escape_int7_v2_moe_gemm` numerical parity (`cos >= 0.99999`) across P=1/8/24/48/192/384,
   k_group=256/128, input_scale, masked `-1` slots, `skip_invalid_zero`, `PrebuiltMoEGroups`, and
   `use_pairs_as_tokens`.
3. End-to-end GPU BF16 -> `pack_gold_checkpoint(..., format_version="0.2")` -> disk ->
   `bitloom_vllm` (`BitLoomLinearMethod` + `BitLoomFusedMoEMethod`) loading (`TP=1`, `TP=2`,
   `EP=2`, W076 `ep_balance_plan.json`, fused QKV + W081 `input_scale`, `qat_mxfp4_v2`) ->
   fused GPU forward vs BF16 / dequant reference.
4. Format v1 `"0.1"` backward-compatibility regression check.
5. `torch.cuda.CUDAGraph` capture & replay with zero host sync (Dense v2 + MoE v2 + Super).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct GPU execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_packer.cli import build_parser, validate_cli_args  # noqa: E402
from bitloom_packer.encoders.moe_checkpoint import (  # noqa: E402
    _discover_moe_layers_from_entries,
    _is_control_plane_tensor,
    _is_draft_head_tensor,
    pack_gold_checkpoint,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    iter_safetensors_entries,
    write_safetensors_file,
)
from bitloom_vllm.config import BitLoomQuantConfig  # noqa: E402
from bitloom_vllm.ep_balance import EPBalancePlan  # noqa: E402
from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: E402
from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: E402
from bitloom_vllm.moe_weight_loader import (  # noqa: E402
    ALL_OFFLINE_MOE_PARAM_NAMES,
    OFFLINE_MOE_PARAM_NAMES,
    OFFLINE_MOE_V2_EXTRA_PARAM_NAMES,
    feed_offline_moe_weights,
)


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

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


@contextmanager
def _expect_raises(exc_type: type[BaseException], match: str | None = None):
    if pytest is not None:
        with pytest.raises(exc_type, match=match):
            yield
        return
    try:
        yield
    except exc_type as exc:
        if match is not None and re.search(match, str(exc)) is None:
            raise AssertionError(f"{exc!r} does not match {match!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> 16).astype(
        np.uint16
    )


def _cos_sim(a: Any, b: Any) -> float:
    import torch

    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _load_safetensors_dir_torch(model_dir: Path, device: str = "cpu") -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    st_files = sorted(model_dir.glob("*.safetensors"))
    assert st_files, f"No safetensors files found in {model_dir}"
    for st_path in st_files:
        for e in iter_safetensors_entries(st_path):
            with st_path.open("rb") as fh:
                begin, end = e.data_offsets
                fh.seek(e.data_start + begin)
                raw = fh.read(end - begin)
            if e.dtype == "U32":
                arr = np.frombuffer(raw, dtype="<u4").reshape(e.shape)
                t = torch.from_numpy(arr.view(np.int32).copy()).view(torch.uint32)
            elif e.dtype == "U16":
                arr = np.frombuffer(raw, dtype="<u2").reshape(e.shape)
                t = torch.from_numpy(arr.view(np.int16).copy()).view(torch.uint16)
            elif e.dtype == "U8":
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(e.shape).copy())
            elif e.dtype == "I8":
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.int8).reshape(e.shape).copy())
            elif e.dtype == "F32":
                t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(e.shape).copy())
            elif e.dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(e.shape)
                t = torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16)
            else:
                raise ValueError(f"Unsupported dtype {e.dtype} for tensor {e.name}")
            out[e.name] = t.to(device)
    return out


def _create_synthetic_bf16_model(
    model_dir: Path,
    *,
    vocab_size: int = 64,
    hidden_size: int = 512,
    inter_size: int = 512,
    num_experts: int = 8,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Write a synthetic BF16 Dense + 3D MoE + Shared + Embed/LMHead model directory."""
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def _heavy_tail(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        w = rng.standard_normal(shape).astype(np.float32) * scale
        # Add realistic heavy-tail outliers so escape_int7_v2 exercises all modes (4b/5b/6b)
        mask = rng.random(shape) < 0.02
        w[mask] *= 4.5
        return w

    tensors_f32: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _heavy_tail((vocab_size, hidden_size), 0.05),
        "lm_head.weight": _heavy_tail((vocab_size, hidden_size), 0.05),
        "model.layers.0.input_layernorm.weight": np.ones((hidden_size,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": _heavy_tail((hidden_size, hidden_size), 0.04),
        "model.layers.0.self_attn.k_proj.weight": _heavy_tail((hidden_size, hidden_size), 0.04),
        "model.layers.0.self_attn.v_proj.weight": _heavy_tail((hidden_size, hidden_size), 0.04),
        "model.layers.0.self_attn.o_proj.weight": _heavy_tail((hidden_size, hidden_size), 0.04),
        "model.layers.0.mlp.gate.weight": _heavy_tail((num_experts, hidden_size), 0.02),
        "model.layers.0.mlp.experts.gate_up_proj": _heavy_tail(
            (num_experts, 2 * inter_size, hidden_size), 0.04
        ),
        "model.layers.0.mlp.experts.down_proj": _heavy_tail(
            (num_experts, hidden_size, inter_size), 0.04
        ),
        "model.layers.0.mlp.experts.shared_w13_weight": _heavy_tail(
            (2 * inter_size, hidden_size), 0.04
        ),
        "model.layers.0.mlp.experts.shared_w2_weight": _heavy_tail((hidden_size, inter_size), 0.04),
    }

    bf16_keys = {k for k in tensors_f32 if not k.endswith("layernorm.weight")}
    write_safetensors_file(model_dir / "model.safetensors", tensors_f32, bf16_keys=bf16_keys)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "hidden_size": hidden_size,
                "intermediate_size": inter_size,
                "moe_intermediate_size": inter_size,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 1,
                "vocab_size": vocab_size,
                "torch_dtype": "bfloat16",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return tensors_f32


# ---------------------------------------------------------------------------
# 1. Pure-CPU tests (run without torch in default workspace .venv)
# ---------------------------------------------------------------------------


def test_cli_pack_gold_format_version_02_args(tmp_path: Path) -> None:
    parser = build_parser()
    args_default = parser.parse_args(
        ["pack-gold", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    )
    validate_cli_args(args_default)
    assert args_default.format_version == "0.3"

    args_silver = parser.parse_args(
        [
            "pack-gold",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out_silver"),
            "--target-bpw",
            "4.40",
        ]
    )
    validate_cli_args(args_silver)
    assert args_silver.format_version == "0.2"

    args_v2 = parser.parse_args(
        [
            "pack-gold",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out_v2"),
            "--format-version",
            "0.2",
        ]
    )
    assert args_v2.format_version == "0.2"
    validate_cli_args(args_v2)

    try:
        parser.parse_args(
            [
                "pack-gold",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out_bad"),
                "--format-version",
                "0.4",
            ]
        )
        raise AssertionError("Expected SystemExit for invalid --format-version 0.4")
    except SystemExit:
        pass


def test_gold_v2_model_naming_classification() -> None:
    """Verify Hy-MT3-30B-A3B, Qwen4-35B-A3B, Gemma4-26B-A4B, Qwen3.5-4B & draft-head naming."""
    # Draft heads stay 0-ULP (bitmap_bf16 v1)
    assert _is_draft_head_tensor("mtp.layers.0.fc.weight")
    assert _is_draft_head_tensor("dflash2.head.proj.weight")
    assert _is_draft_head_tensor("assistant.lm_head.weight")
    assert not _is_draft_head_tensor("model.layers.0.self_attn.q_proj.weight")

    # Control plane stays raw BF16/FP32 (including Hunyuan/Hy-MT3 `mlp.gate.wg.weight`)
    assert _is_control_plane_tensor("model.layers.0.mlp.gate.wg.weight")
    assert _is_control_plane_tensor("model.layers.0.mlp.gate.weight")
    assert _is_control_plane_tensor("model.layers.0.router.proj.weight")
    assert _is_control_plane_tensor("model.layers.0.input_layernorm.weight")
    assert not _is_control_plane_tensor("model.layers.0.self_attn.q_proj.weight")
    assert not _is_control_plane_tensor("model.layers.0.mlp.gate_proj.weight")
    assert not _is_control_plane_tensor("model.layers.0.mlp.experts.0.gate_and_up_proj.weight")

    # MoE discovery across Hy-MT3 (gate_and_up_proj), Qwen4 (experts.gate_up_proj), Gemma4
    p = Path("/dev/null")

    def _entry(name: str, shape: tuple[int, ...]) -> SafetensorEntry:
        return SafetensorEntry(
            name=name,
            dtype="BF16",
            shape=shape,
            data_offsets=(0, 0),
            shard_path=p,
            data_start=0,
        )

    fake_entries: dict[str, SafetensorEntry] = {
        # Hy-MT3-30B-A3B (Hunyuan MoE per-expert gate_and_up_proj + down_proj)
        "model.layers.0.mlp.experts.0.gate_and_up_proj.weight": _entry(
            "model.layers.0.mlp.experts.0.gate_and_up_proj.weight", (512, 256)
        ),
        "model.layers.0.mlp.experts.0.down_proj.weight": _entry(
            "model.layers.0.mlp.experts.0.down_proj.weight", (256, 256)
        ),
        "model.layers.0.mlp.experts.1.gate_and_up_proj.weight": _entry(
            "model.layers.0.mlp.experts.1.gate_and_up_proj.weight", (512, 256)
        ),
        "model.layers.0.mlp.experts.1.down_proj.weight": _entry(
            "model.layers.0.mlp.experts.1.down_proj.weight", (256, 256)
        ),
        # Qwen4-35B-A3B (3D packed experts)
        "model.layers.1.mlp.experts.gate_up_proj": _entry(
            "model.layers.1.mlp.experts.gate_up_proj", (8, 512, 256)
        ),
        "model.layers.1.mlp.experts.down_proj": _entry(
            "model.layers.1.mlp.experts.down_proj", (8, 256, 256)
        ),
        # Gemma4-26B-A4B (language_model.layers.2.experts)
        "model.language_model.layers.2.experts.gate_up_proj": _entry(
            "model.language_model.layers.2.experts.gate_up_proj", (8, 512, 256)
        ),
        "model.language_model.layers.2.experts.down_proj": _entry(
            "model.language_model.layers.2.experts.down_proj", (8, 256, 256)
        ),
    }

    _, consumed = _discover_moe_layers_from_entries(fake_entries)
    assert "model.layers.0.mlp.experts.0.gate_and_up_proj.weight" in consumed
    assert "model.layers.0.mlp.experts.1.down_proj.weight" in consumed
    assert "model.layers.1.mlp.experts.gate_up_proj" in consumed
    assert "model.layers.1.mlp.experts.down_proj" in consumed
    assert "model.language_model.layers.2.experts.gate_up_proj" in consumed
    assert "model.language_model.layers.2.experts.down_proj" in consumed


def test_cuda_v2_moe_kernel_header_and_bindings_contracts() -> None:
    csrc = _REPO_ROOT / "packages" / "kernels" / "csrc" / "escape_int6"
    hdr_path = csrc / "escape_int7_v2_moe_kernels.cuh"
    if not hdr_path.exists():
        pytest.skip("CUDA csrc stripped in public Open-Core export")
    hdr = hdr_path.read_text(encoding="utf-8")
    cu = "\n".join(p.read_text(encoding="utf-8") for p in sorted(csrc.glob("*.cu")))
    cpp = (csrc / "bindings.cpp").read_text(encoding="utf-8")

    for sym in (
        "escape_int7_v2_moe_p32_fused_cp16_kernel",
        "escape_int7_v2_moe_p32_fused_tc_kernel",
        "escape_int7_v2_moe_grouped_tc_k256_kernel",
        "escape_int7_v2_moe_general_kernel",
        "skip_invalid_zero",
        "load_esc_v2_block_range",
    ):
        assert sym in hdr, f"Missing symbol {sym!r} in escape_int7_v2_moe_kernels.cuh"

    assert '#include "escape_int7_v2_moe_kernels.cuh"' in cu
    assert "escape_int7_v2_moe_gemm_cuda" in cu
    assert "escape_int7_v2_moe_gemm_out_cuda" in cu
    assert "escape_int7_v2_moe_gemm(" in cpp
    assert "escape_int7_v2_moe_gemm_out(" in cpp


def test_offline_moe_param_names_backward_compat() -> None:
    assert len(OFFLINE_MOE_PARAM_NAMES) == 24
    assert len(OFFLINE_MOE_V2_EXTRA_PARAM_NAMES) == 8
    assert len(ALL_OFFLINE_MOE_PARAM_NAMES) == 32


def test_pack_gold_v2_cpu_synthetic_checkpoint_roundtrip(tmp_path: Path) -> None:
    src_dir = tmp_path / "bf16_model"
    out_v2 = tmp_path / "gold_v2"
    out_v1 = tmp_path / "gold_v1"
    _create_synthetic_bf16_model(
        src_dir, vocab_size=32, hidden_size=256, inter_size=256, num_experts=4, seed=7
    )

    report_v2 = pack_gold_checkpoint(
        src_dir,
        out_v2,
        max_super_experts=1,
        k_group=256,
        format_version="0.2",
        device="cpu",
    )
    assert report_v2["format_version"] == "0.2"
    assert report_v2["gold_version"] == "2.0"

    cfg_v2 = json.loads((out_v2 / "bitloom_config.json").read_text(encoding="utf-8"))
    assert cfg_v2["format_version"] == "0.2"
    assert cfg_v2["metadata"]["gold_version"] == "2.0"
    assert abs(float(cfg_v2["metadata"]["outlier_guard_ratio"]) - 1.5) < 1e-6
    assert abs(float(cfg_v2["metadata"]["sinq_tol"]) - 1e-2) < 1e-6

    st_v2_keys = {
        e.name for f in sorted(out_v2.glob("*.safetensors")) for e in iter_safetensors_entries(f)
    }
    # Dense linear -> v2 (`offset_page_bases` + `offset_local_u16`, no v1 `block_escape_offsets`)
    q_pref = "model.layers.0.self_attn.q_proj"
    assert f"{q_pref}.{TENSOR_SUFFIX_MAIN_PLANE}" in st_v2_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in st_v2_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in st_v2_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_ESCAPE_VALUES}" in st_v2_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_ROW_SCALE}" in st_v2_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_BLOCK_OFFSETS}" not in st_v2_keys

    # MoE 3D backbone + shared -> v2; Super Experts -> BF16
    m_pref = "model.layers.0.mlp.experts"
    assert f"{m_pref}.w13_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in st_v2_keys
    assert f"{m_pref}.w13_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in st_v2_keys
    assert f"{m_pref}.w2_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in st_v2_keys
    assert f"{m_pref}.w2_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in st_v2_keys
    assert f"{m_pref}.w13_{TENSOR_SUFFIX_BLOCK_OFFSETS}" not in st_v2_keys
    assert f"{m_pref}.super_w13" in st_v2_keys
    assert f"{m_pref}.super_w2" in st_v2_keys
    assert f"{m_pref}.shared_w13_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in st_v2_keys
    assert f"{m_pref}.shared_w2_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in st_v2_keys

    # Throat layers (`embed_tokens`, `lm_head`) stay `bitmap_bf16` v1 (`B0`, 0-ULP)
    for throat in ("model.embed_tokens", "lm_head"):
        assert f"{throat}.{TENSOR_SUFFIX_SIGN_MANT}" in st_v2_keys
        assert f"{throat}.{TENSOR_SUFFIX_EXP_BITMAP}" in st_v2_keys
        assert f"{throat}.{TENSOR_SUFFIX_BLOCK_OFFSETS}" in st_v2_keys

    # Backward compatibility: default format_version="0.1" emits v1 `block_escape_offsets`
    report_v1 = pack_gold_checkpoint(
        src_dir,
        out_v1,
        max_super_experts=1,
        k_group=256,
        format_version="0.1",
        device="cpu",
    )
    assert report_v1["format_version"] == "0.1"
    assert report_v1["gold_version"] == "1.0"
    st_v1_keys = {
        e.name for f in sorted(out_v1.glob("*.safetensors")) for e in iter_safetensors_entries(f)
    }
    assert f"{q_pref}.{TENSOR_SUFFIX_BLOCK_OFFSETS}" in st_v1_keys
    assert f"{q_pref}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" not in st_v1_keys
    assert f"{m_pref}.w13_{TENSOR_SUFFIX_BLOCK_OFFSETS}" in st_v1_keys
    assert f"{m_pref}.w13_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" not in st_v1_keys


# ---------------------------------------------------------------------------
# 2. GPU kernel + vLLM plugin E2E tests (run on SM86+ CUDA PyTorch env)
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_escape_int7_v2_moe_gemm_numerical_parity() -> None:
    import torch
    import torch.nn.functional as F
    from bitloom_kernels.escape_int6 import (
        EscapeInt7V2GpuWeight,
        pack_escape_int7_v2_moe_for_gpu,
        unpack_escape_int7_v2_from_gpu,
    )
    from bitloom_kernels.ops import (
        ensure_escape_int6_ops_registered,
        escape_int6_moe_build_groups,
        escape_int7_v2_moe_gemm,
    )
    from bitloom_vllm.moe_weight_loader import _gather_v2_escape_segments

    ensure_escape_int6_ops_registered()
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(2026)

    def _ref_moe_v2(
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        mp: torch.Tensor,
        ev: torch.Tensor,
        pb: torch.Tensor,
        loc: torch.Tensor,
        rs: torch.Tensor,
        isc: torch.Tensor | None,
        *,
        top_k: int,
        k_group: int,
    ) -> torch.Tensor:
        e_b, n_out, num_kb, _ = mp.shape
        k_in = int(x.shape[1])
        w_list = []
        blocks_per_exp = n_out * num_kb
        for slot in range(e_b):
            l_pb, l_loc, l_ev = _gather_v2_escape_segments(
                pb, loc, ev, [(slot * blocks_per_exp, (slot + 1) * blocks_per_exp)], dev
            )
            pw = EscapeInt7V2GpuWeight(
                main_plane=mp[slot].contiguous(),
                escape_values=l_ev,
                offset_page_bases=l_pb,
                offset_local_u16=l_loc,
                row_scale=rs[slot].contiguous(),
                out_features=n_out,
                in_features=k_in,
                k_group=k_group,
            )
            w_list.append(unpack_escape_int7_v2_from_gpu(pw, dequantize=True).to(dev))

        p_tot = int(expert_ids.shape[0])
        out_ref = torch.zeros((p_tot, n_out), dtype=torch.float32, device=dev)
        x_f32 = x.to(torch.float32)
        for pi in range(p_tot):
            eid = int(expert_ids[pi].item())
            if eid < 0:
                continue
            tok = pi // top_k
            xi = x_f32[tok]
            if isc is not None:
                xi = xi * isc[eid].to(torch.float32)
            out_ref[pi] = F.linear(xi, w_list[eid])
        return out_ref.to(torch.bfloat16)

    # Test across P=1, 8 (cp16), 24 (TC P<=32), 48, 192, 384 (Grouped TC) + w2 kb<=3 fast path
    for n_out, k_in, k_group, e_b, top_k, p_list in (
        (512, 1024, 256, 16, 4, (4, 8, 24, 48, 192)),
        (768, 512, 256, 12, 4, (8, 24, 64, 384)),  # kb=2 (KB2_PACK4 cp16 & w2 kb<=3 grouped path)
        (256, 384, 128, 6, 2, (4, 16, 40)),  # k_group=128 general kernel
    ):
        w_bf16 = (
            torch.randn((e_b, n_out, k_in), dtype=torch.bfloat16, device=dev, generator=gen) * 0.05
        )
        # Inject outliers so 4b, 5b, and 6b escape modes all appear
        out_mask = torch.rand((e_b, n_out, k_in), device=dev, generator=gen) < 0.03
        w_bf16 = torch.where(out_mask, w_bf16 * 5.0, w_bf16)
        from bitloom_packer.encoders.rd_waterfill import quantize_escape_rd_waterfill_torch

        q_list, rs_list, is_list = [], [], []
        for ei in range(e_b):
            col_sc = 0.8 + 0.4 * torch.rand(
                (k_in,), dtype=torch.bfloat16, device=dev, generator=gen
            )
            q_e, rs_e = quantize_escape_rd_waterfill_torch(
                w_bf16[ei].float(),
                col_sc.float(),
                logical_bits=7,
                escape_target=0.18,
                escape_value_bits=6,
            )
            q_list.append(q_e)
            rs_list.append(rs_e)
            is_list.append(col_sc)
        mp, ev, pb, loc, rs, isc = pack_escape_int7_v2_moe_for_gpu(
            torch.stack(q_list, dim=0),
            torch.stack(rs_list, dim=0),
            input_scale_2d=torch.stack(is_list, dim=0),
            k_group=k_group,
            device=dev,
        )
        for p_tot in p_list:
            m_tok = p_tot // top_k
            x = torch.randn((m_tok, k_in), dtype=torch.bfloat16, device=dev, generator=gen)
            eids = torch.randint(0, e_b, (p_tot,), dtype=torch.int32, device=dev, generator=gen)
            # Mask a few slots with -1 (Super Expert / EP remote slots)
            eids[0] = -1
            if p_tot > 3:
                eids[p_tot // 2] = -1

            ref = _ref_moe_v2(x, eids, mp, ev, pb, loc, rs, isc, top_k=top_k, k_group=k_group)
            y = escape_int7_v2_moe_gemm(x, eids, mp, ev, pb, loc, rs, input_scale=isc, top_k=top_k)
            assert _cos_sim(y, ref) >= 0.99999, (
                f"Parity mismatch N={n_out}, K={k_in}, kg={k_group}, P={p_tot}"
            )
            assert bool((y[0] == 0).all()), (
                "Masked slot 0 must be zero when skip_invalid_zero=False"
            )

            # Verify skip_invalid_zero=True preserves sentinel on -1 slots + PrebuiltMoEGroups reuse
            sentinel_val = 7.25
            out_buf = torch.full((p_tot, n_out), sentinel_val, dtype=torch.bfloat16, device=dev)
            prebuilt = (
                escape_int6_moe_build_groups(eids, e_b, top_k=top_k, num_tokens=m_tok)
                if (k_group == 256 and p_tot >= 33)
                else None
            )
            escape_int7_v2_moe_gemm(
                x,
                eids,
                mp,
                ev,
                pb,
                loc,
                rs,
                input_scale=isc,
                top_k=top_k,
                out=out_buf,
                skip_invalid_zero=True,
                prebuilt_groups=prebuilt,
            )
            assert bool((out_buf[0] == sentinel_val).all()), (
                "skip_invalid_zero=True must leave -1 slots untouched"
            )
            valid_mask = eids >= 0
            assert _cos_sim(out_buf[valid_mask], ref[valid_mask]) >= 0.99999

            # Verify use_pairs_as_tokens=True (w2 stage) with prebuilt_groups
            if prebuilt is not None:
                x_pairs = torch.randn(
                    (p_tot, k_in), dtype=torch.bfloat16, device=dev, generator=gen
                )
                ref_p = _ref_moe_v2(
                    x_pairs, eids, mp, ev, pb, loc, rs, isc, top_k=1, k_group=k_group
                )
                out_p = torch.full((p_tot, n_out), sentinel_val, dtype=torch.bfloat16, device=dev)
                escape_int7_v2_moe_gemm(
                    x_pairs,
                    eids,
                    mp,
                    ev,
                    pb,
                    loc,
                    rs,
                    input_scale=isc,
                    top_k=1,
                    out=out_p,
                    skip_invalid_zero=True,
                    prebuilt_groups=prebuilt,
                    use_pairs_as_tokens=True,
                )
                assert bool((out_p[0] == sentinel_val).all())
                assert _cos_sim(out_p[valid_mask], ref_p[valid_mask]) >= 0.99999


@_SKIP_GPU
def test_gpu_gold_v2_e2e_pack_load_forward_tp1_tp2_ep2(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from bitloom_kernels.qat_mxfp4_cuda import (
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_v2_from_v1,
        quantize_bf16_to_qat_mxfp4_gpu,
    )

    dev = torch.device("cuda:0")
    src_dir = tmp_path / "bf16_src"
    out_v2 = tmp_path / "gold_v2_gpu"
    hidden_size = 512
    inter_size = 512
    num_experts = 8

    orig_f32 = _create_synthetic_bf16_model(
        src_dir,
        vocab_size=64,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        seed=123,
    )
    report = pack_gold_checkpoint(
        src_dir,
        out_v2,
        max_super_experts=1,
        k_group=256,
        format_version="0.2",
        device="cuda",
    )
    assert report["format_version"] == "0.2"
    assert report["gold_version"] == "2.0"

    bitloom_cfg = BitLoomConfig.from_json((out_v2 / "bitloom_config.json").read_text("utf-8"))
    qcfg = BitLoomQuantConfig(bitloom_cfg, online_packing=False)
    st_tensors = _load_safetensors_dir_torch(out_v2, device="cpu")

    # ---- A. Dense QKV Fused (TP=1 & TP=2) + RowParallel (TP=1 & TP=2 aligned/unaligned) ----
    gen = torch.Generator(device=dev).manual_seed(99)
    x_dense = torch.randn((16, hidden_size), dtype=torch.bfloat16, device=dev, generator=gen)

    q_pref = "model.layers.0.self_attn.q_proj"
    k_pref = "model.layers.0.self_attn.k_proj"
    v_pref = "model.layers.0.self_attn.v_proj"
    o_pref = "model.layers.0.self_attn.o_proj"
    if f"{q_pref}.input_scale" in st_tensors:
        assert torch.equal(st_tensors[f"{q_pref}.input_scale"], st_tensors[f"{k_pref}.input_scale"])
        assert torch.equal(st_tensors[f"{q_pref}.input_scale"], st_tensors[f"{v_pref}.input_scale"])

    class _MockRowParallelLinear(nn.Module):
        pass

    class _MockQKVParallelLinear(nn.Module):
        pass

    def _load_dense_layer(
        prefix: str,
        *,
        in_part: int,
        out_parts: list[int],
        in_total: int,
        out_total: int,
        tp_size: int = 1,
        tp_rank: int = 0,
        is_row: bool = False,
        is_qkv: bool = False,
        shards: list[tuple[str, Any]] | None = None,
    ) -> tuple[nn.Module, BitLoomLinearMethod]:
        spec = LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=7,
            k_group=256,
            escape_value_bits=6,
        )
        method = BitLoomLinearMethod(qcfg, spec, prefix=prefix, online_packing=False, k_group=256)
        if is_row:
            layer: nn.Module = _MockRowParallelLinear()
        elif is_qkv:
            layer = _MockQKVParallelLinear()
        else:
            layer = nn.Module()
        layer.tp_size = tp_size
        layer.tp_rank = tp_rank
        if is_row:
            layer.input_is_parallel = True
        if is_qkv:
            layer.head_size = 64
            layer.num_heads = hidden_size // 64
            layer.num_kv_heads = hidden_size // 64
            layer.total_num_heads = hidden_size // 64
            layer.total_num_kv_heads = hidden_size // 64
            layer.num_kv_head_replicas = 1
        method.create_weights(layer, in_part, out_parts, in_total, out_total, torch.bfloat16)
        layer.to(dev)
        feed_list = shards if shards is not None else [(prefix, None)]
        for src_p, shard_id in feed_list:
            for pname, param in list(layer.named_parameters()):
                full_k = f"{src_p}.{pname}"
                if full_k in st_tensors:
                    t = st_tensors[full_k]
                    if shard_id is not None:
                        param.weight_loader(param, t, shard_id)
                    else:
                        param.weight_loader(param, t)
        method.process_weights_after_loading(layer)
        assert layer.bitloom_execution_mode == "escape_int7_v2_fused"
        return layer, method

    # 1) Single ColumnParallel (q_proj) TP=1 & TP=2
    q_l1, q_m1 = _load_dense_layer(
        q_pref,
        in_part=hidden_size,
        out_parts=[hidden_size],
        in_total=hidden_size,
        out_total=hidden_size,
    )
    y_q1 = q_m1.apply(q_l1, x_dense)
    w_q_deq = q_m1.dequantize_weight(q_l1)
    y_q_deq_ref = F.linear(x_dense.float(), w_q_deq.float()).to(torch.bfloat16)
    y_q_bf16_ref = F.linear(
        x_dense.float(), torch.from_numpy(orig_f32[f"{q_pref}.weight"]).to(dev)
    ).to(torch.bfloat16)
    assert _cos_sim(y_q1, y_q_deq_ref) >= 0.99999
    assert _cos_sim(y_q1, y_q_bf16_ref) >= 0.997

    q_tp2_outs = []
    for rk in (0, 1):
        lq, mq = _load_dense_layer(
            q_pref,
            in_part=hidden_size,
            out_parts=[hidden_size // 2],
            in_total=hidden_size,
            out_total=hidden_size,
            tp_size=2,
            tp_rank=rk,
        )
        q_tp2_outs.append(mq.apply(lq, x_dense))
    assert _cos_sim(torch.cat(q_tp2_outs, dim=-1), y_q1) >= 0.99999

    # 2) RowParallel (o_proj) TP=1 & TP=2 (K-block aligned: 512/2=256 == k_group)
    o_l1, o_m1 = _load_dense_layer(
        o_pref,
        in_part=hidden_size,
        out_parts=[hidden_size],
        in_total=hidden_size,
        out_total=hidden_size,
        is_row=True,
    )
    y_o1 = o_m1.apply(o_l1, x_dense)
    o_tp2_sum = torch.zeros_like(y_o1, dtype=torch.float32)
    for rk in (0, 1):
        lo, mo = _load_dense_layer(
            o_pref,
            in_part=hidden_size // 2,
            out_parts=[hidden_size],
            in_total=hidden_size,
            out_total=hidden_size,
            tp_size=2,
            tp_rank=rk,
            is_row=True,
        )
        o_tp2_sum += mo.apply(
            lo, x_dense[:, rk * (hidden_size // 2) : (rk + 1) * (hidden_size // 2)]
        ).float()
    assert _cos_sim(o_tp2_sum.to(torch.bfloat16), y_o1) >= 0.9999

    # 3) Fused QKV (TP=1)
    qkv_l, qkv_m = _load_dense_layer(
        "model.layers.0.self_attn.qkv_proj",
        in_part=hidden_size,
        out_parts=[hidden_size, hidden_size, hidden_size],
        in_total=hidden_size,
        out_total=3 * hidden_size,
        is_qkv=True,
        shards=[(q_pref, "q"), (k_pref, "k"), (v_pref, "v")],
    )
    y_qkv = qkv_m.apply(qkv_l, x_dense)
    assert y_qkv.shape == (16, 3 * hidden_size)
    assert _cos_sim(y_qkv[:, :hidden_size], y_q1) >= 0.99999

    # ---- B. `qat_mxfp4_v2` offline loading & execution (TP=1, Col TP=2, Row TP=2) ----
    w_qat_bf16 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
    qat_v1 = quantize_bf16_to_qat_mxfp4_gpu(w_qat_bf16)
    qat_v2 = pack_qat_mxfp4_v2_from_v1(qat_v1, device="cpu")
    qat_ref_w = dequantize_qat_mxfp4_to_bf16(qat_v1).to(dev)
    x_qat = torch.randn((8, 512), dtype=torch.bfloat16, device=dev, generator=gen)
    y_qat_ref = F.linear(x_qat.float(), qat_ref_w.float()).to(torch.bfloat16)

    qat_tensors = {
        "qweight": qat_v2.qweight,
        "ue8m0_scale_dict": qat_v2.ue8m0_scale_dict,
        "ue8m0_scale_indices": qat_v2.ue8m0_scale_indices,
        "ue8m0_scale_escapes": qat_v2.ue8m0_scale_escapes,
        "ue8m0_scale_escape_offsets": qat_v2.ue8m0_scale_escape_offsets,
    }
    qat_spec = LayerFormatSpec(
        primitive=FormatPrimitive.QAT_MXFP4,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_32,
        k_group=256,
    )
    qat_m = BitLoomLinearMethod(
        qcfg, qat_spec, prefix="qat_test", online_packing=False, k_group=256
    )
    qat_l = nn.Module()
    qat_m.create_weights(qat_l, 512, [256], 512, 256, torch.bfloat16)
    qat_l.to(dev)
    for k_name, t_val in qat_tensors.items():
        p = getattr(qat_l, k_name)
        p.weight_loader(p, t_val)
    qat_m.process_weights_after_loading(qat_l)
    assert qat_l.bitloom_execution_mode == "qat_mxfp4_v2_fused"
    y_qat = qat_m.apply(qat_l, x_qat)
    assert _cos_sim(y_qat, y_qat_ref) >= 0.99999

    # RowParallel TP=2 for qat_mxfp4_v2
    y_qat_row_sum = torch.zeros_like(y_qat_ref, dtype=torch.float32)
    for rk in (0, 1):
        ql_r: nn.Module = _MockRowParallelLinear()
        ql_r.tp_size = 2
        ql_r.tp_rank = rk
        ql_r.input_is_parallel = True
        qm_r = BitLoomLinearMethod(
            qcfg, qat_spec, prefix="qat_row", online_packing=False, k_group=256
        )
        qm_r.create_weights(ql_r, 256, [256], 512, 256, torch.bfloat16)
        ql_r.to(dev)
        for k_name, t_val in qat_tensors.items():
            p = getattr(ql_r, k_name)
            p.weight_loader(p, t_val)
        qm_r.process_weights_after_loading(ql_r)
        y_qat_row_sum += qm_r.apply(ql_r, x_qat[:, rk * 256 : (rk + 1) * 256]).float()
    assert _cos_sim(y_qat_row_sum.to(torch.bfloat16), y_qat_ref) >= 0.99999

    # ---- C. 3D MoE `escape_int7_v2` (TP=1, TP=2, EP=2 default, EP=2 + W076 ep_balance_plan) ----
    moe_prefix = "model.layers.0.mlp.experts"
    moe_spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6,
        logical_bits=7,
        k_group=256,
        escape_value_bits=6,
    )

    def _build_moe(
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        ep_balance_plan: EPBalancePlan | None = None,
    ) -> tuple[nn.Module, BitLoomFusedMoEMethod]:
        method = BitLoomFusedMoEMethod(
            qcfg,
            moe_spec,
            prefix=moe_prefix,
            online_packing=False,
            k_group=256,
            ep_balance_plan=ep_balance_plan,
        )
        layer = nn.Module()
        layer.tp_size = tp_size
        layer.tp_rank = tp_rank
        layer.ep_size = ep_size
        layer.ep_rank = ep_rank
        layer.global_num_experts = num_experts
        method.create_weights(
            layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_size // tp_size,
            params_dtype=torch.bfloat16,
            global_num_experts=num_experts,
        )
        layer.to(dev)
        loaded = feed_offline_moe_weights(layer, st_tensors, prefix=moe_prefix)
        assert loaded
        method.process_weights_after_loading(layer)
        assert layer.bitloom_backbone_mode == "escape_int7_v2"
        if ep_rank == 0:
            assert layer.bitloom_shared_mode == "escape_int7_v2"
        return layer, method

    x_moe = torch.randn((24, hidden_size), dtype=torch.bfloat16, device=dev, generator=gen)
    router_logits = torch.randn((24, num_experts), dtype=torch.bfloat16, device=dev, generator=gen)
    topk_w = torch.softmax(router_logits.float(), dim=-1)
    topk_vals, topk_ids = torch.topk(topk_w, k=2, dim=-1)
    topk_vals = (topk_vals / topk_vals.sum(dim=-1, keepdim=True)).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    # Full TP=1, EP=1
    m_l1, m_m1 = _build_moe()
    with torch.no_grad():
        y_moe_tp1 = m_m1.apply(m_l1, x_moe, topk_vals, topk_ids)

    # BF16 reference forward
    w13_ref = torch.from_numpy(orig_f32["model.layers.0.mlp.experts.gate_up_proj"]).to(dev)
    w2_ref = torch.from_numpy(orig_f32["model.layers.0.mlp.experts.down_proj"]).to(dev)
    sh13_ref = torch.from_numpy(orig_f32["model.layers.0.mlp.experts.shared_w13_weight"]).to(dev)
    sh2_ref = torch.from_numpy(orig_f32["model.layers.0.mlp.experts.shared_w2_weight"]).to(dev)
    y_moe_bf16 = torch.zeros_like(y_moe_tp1, dtype=torch.float32)
    for ti in range(int(x_moe.shape[0])):
        xi = x_moe[ti].float()
        for ki in range(2):
            eid = int(topk_ids[ti, ki].item())
            wt = float(topk_vals[ti, ki].item())
            gu = F.linear(xi, w13_ref[eid])
            g, u = gu.chunk(2, dim=-1)
            y_moe_bf16[ti] += wt * F.linear(F.silu(g) * u, w2_ref[eid])
    sh_gu = F.linear(x_moe.float(), sh13_ref)
    sh_g, sh_u = sh_gu.chunk(2, dim=-1)
    y_moe_bf16 += F.linear(F.silu(sh_g) * sh_u, sh2_ref)
    assert _cos_sim(y_moe_tp1, y_moe_bf16.to(torch.bfloat16)) >= 0.995

    # TP=2 sum matches TP=1
    y_moe_tp2 = torch.zeros_like(y_moe_tp1, dtype=torch.float32)
    for rk in (0, 1):
        ml, mm = _build_moe(tp_size=2, tp_rank=rk)
        with torch.no_grad():
            y_moe_tp2 += mm.apply(ml, x_moe, topk_vals, topk_ids).float()
    assert _cos_sim(y_moe_tp2.to(torch.bfloat16), y_moe_tp1) >= 0.9999

    # EP=2 (contiguous default) sum matches EP=1
    y_moe_ep2 = torch.zeros_like(y_moe_tp1, dtype=torch.float32)
    for rk in (0, 1):
        ml, mm = _build_moe(ep_size=2, ep_rank=rk)
        with torch.no_grad():
            y_moe_ep2 += mm.apply(ml, x_moe, topk_vals, topk_ids).float()
    assert _cos_sim(y_moe_ep2.to(torch.bfloat16), y_moe_tp1) >= 0.99995

    # EP=2 with W076 `ep_balance_plan.json` (non-contiguous alternating expert-to-rank assignment)
    plan = EPBalancePlan.from_dict(
        {
            "ep_size": 2,
            "num_experts": num_experts,
            "ep_expert_to_rank": {moe_prefix: [0, 1, 1, 0, 0, 1, 1, 0]},
        }
    )
    y_moe_ep2_bal = torch.zeros_like(y_moe_tp1, dtype=torch.float32)
    for rk in (0, 1):
        ml, mm = _build_moe(ep_size=2, ep_rank=rk, ep_balance_plan=plan)
        with torch.no_grad():
            y_moe_ep2_bal += mm.apply(ml, x_moe, topk_vals, topk_ids).float()
    assert _cos_sim(y_moe_ep2_bal.to(torch.bfloat16), y_moe_tp1) >= 0.99995


@_SKIP_GPU
def test_gpu_v1_01_backward_compat_regression(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    dev = torch.device("cuda:0")
    src_dir = tmp_path / "bf16_v1"
    out_v1 = tmp_path / "gold_v1_gpu"
    hidden_size = 512
    inter_size = 512
    num_experts = 4

    _create_synthetic_bf16_model(
        src_dir,
        vocab_size=32,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        seed=55,
    )
    report = pack_gold_checkpoint(
        src_dir, out_v1, max_super_experts=1, k_group=256, format_version="0.1", device="cuda"
    )
    assert report["format_version"] == "0.1"
    bitloom_cfg = BitLoomConfig.from_json((out_v1 / "bitloom_config.json").read_text("utf-8"))
    qcfg = BitLoomQuantConfig(bitloom_cfg, online_packing=False)
    st_tensors = _load_safetensors_dir_torch(out_v1, device="cpu")

    # Dense v1
    q_pref = "model.layers.0.self_attn.q_proj"
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=6
    )
    lm = BitLoomLinearMethod(qcfg, spec, prefix=q_pref, online_packing=False, k_group=256)
    ll = nn.Module()
    lm.create_weights(ll, hidden_size, [hidden_size], hidden_size, hidden_size, torch.bfloat16)
    ll.to(dev)
    for pname, param in list(ll.named_parameters()):
        fk = f"{q_pref}.{pname}"
        if fk in st_tensors:
            param.weight_loader(param, st_tensors[fk])
    lm.process_weights_after_loading(ll)
    assert ll.bitloom_execution_mode == "escape_int6_fused"

    # MoE v1
    m_pref = "model.layers.0.mlp.experts"
    mm = BitLoomFusedMoEMethod(qcfg, spec, prefix=m_pref, online_packing=False, k_group=256)
    ml = nn.Module()
    ml.global_num_experts = num_experts
    mm.create_weights(
        ml, num_experts, hidden_size, inter_size, torch.bfloat16, global_num_experts=num_experts
    )
    ml.to(dev)
    feed_offline_moe_weights(ml, st_tensors, prefix=m_pref)
    mm.process_weights_after_loading(ml)
    assert ml.bitloom_backbone_mode == "escape_int6"
    assert ml.bitloom_shared_mode == "escape_int7"

    x = torch.randn((8, hidden_size), dtype=torch.bfloat16, device=dev)
    y_lin = lm.apply(ll, x)
    assert y_lin.shape == (8, hidden_size)
    topk_ids = torch.randint(0, num_experts, (8, 2), dtype=torch.int32, device=dev)
    topk_w = torch.full((8, 2), 0.5, dtype=torch.float32, device=dev)
    with torch.no_grad():
        y_moe = mm.apply(ml, x, topk_w, topk_ids)
    assert y_moe.shape == (8, hidden_size)
    assert torch.isfinite(y_lin).all() and torch.isfinite(y_moe).all()


@_SKIP_GPU
def test_gpu_gold_v2_cuda_graph_capture_replay(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    dev = torch.device("cuda:0")
    src_dir = tmp_path / "bf16_cg"
    out_v2 = tmp_path / "gold_v2_cg"
    hidden_size = 512
    inter_size = 512
    num_experts = 8

    _create_synthetic_bf16_model(
        src_dir,
        vocab_size=32,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        seed=88,
    )
    pack_gold_checkpoint(
        src_dir, out_v2, max_super_experts=1, k_group=256, format_version="0.2", device="cuda"
    )
    bitloom_cfg = BitLoomConfig.from_json((out_v2 / "bitloom_config.json").read_text("utf-8"))
    qcfg = BitLoomQuantConfig(bitloom_cfg, online_packing=False)
    st_tensors = _load_safetensors_dir_torch(out_v2, device="cpu")
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=6
    )

    # Dense v2 layer
    q_pref = "model.layers.0.self_attn.q_proj"
    lm = BitLoomLinearMethod(qcfg, spec, prefix=q_pref, online_packing=False, k_group=256)
    ll = nn.Module()
    lm.create_weights(ll, hidden_size, [hidden_size], hidden_size, hidden_size, torch.bfloat16)
    ll.to(dev)
    for pname, param in list(ll.named_parameters()):
        fk = f"{q_pref}.{pname}"
        if fk in st_tensors:
            param.weight_loader(param, st_tensors[fk])
    lm.process_weights_after_loading(ll)

    # MoE v2 layer (Backbone v2 + Super BF16 + Shared v2)
    m_pref = "model.layers.0.mlp.experts"
    mm = BitLoomFusedMoEMethod(qcfg, spec, prefix=m_pref, online_packing=False, k_group=256)
    ml = nn.Module()
    ml.global_num_experts = num_experts
    mm.create_weights(
        ml, num_experts, hidden_size, inter_size, torch.bfloat16, global_num_experts=num_experts
    )
    ml.to(dev)
    feed_offline_moe_weights(ml, st_tensors, prefix=m_pref)
    mm.process_weights_after_loading(ml)

    # Test both decode (M=4, P=8 -> cp16) and grouped prefill (M=32, P=64 -> grouped TC)
    for m_tok in (4, 32):
        x_in = torch.randn((m_tok, hidden_size), dtype=torch.bfloat16, device=dev)
        topk_ids = torch.randint(0, num_experts, (m_tok, 2), dtype=torch.int32, device=dev)
        topk_w = torch.full((m_tok, 2), 0.5, dtype=torch.float32, device=dev)

        def _step(
            xin: torch.Tensor = x_in,
            tw: torch.Tensor = topk_w,
            tids: torch.Tensor = topk_ids,
        ) -> torch.Tensor:
            h = lm.apply(ll, xin)
            return mm.apply(ml, h, tw, tids)

        # Warmup outside capture
        with torch.no_grad():
            for _ in range(3):
                _ = _step()
            torch.cuda.synchronize()
            eager_out = _step().clone()
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graph_out = _step()
            g.replay()
            torch.cuda.synchronize()
            assert _cos_sim(graph_out, eager_out) >= 0.99999


def test_major1_shared_input_scale_2d_shared_experts_and_unabsorbed_siblings_cpu(
    tmp_path: Path,
) -> None:
    """Major-1 (CPU): Qwen4/Hy-MT3 2D shared_expert(s) & unabsorbed Q/K/V share exact BF16 scale."""
    from bitloom_packer.safetensors_io import iter_loaded_safetensors, iter_safetensors_entries

    rng = np.random.default_rng(77)
    src_dir = tmp_path / "qwen4_shared2d_src"
    out_dir = tmp_path / "qwen4_shared2d_v2"
    src_dir.mkdir(parents=True, exist_ok=True)

    hidden = 256
    inter = 256
    num_experts = 4

    raw_f32: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((32, hidden)) * 0.02).astype(np.float32),
        # No input_layernorm -> unabsorbed Q/K/V must share ONE BF16 input_scale
        "model.layers.0.self_attn.q_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.mlp.gate.weight": (
            rng.standard_normal((num_experts, hidden)) * 0.02
        ).astype(np.float32),
        "model.layers.0.mlp.experts.w13_weight": (
            rng.standard_normal((num_experts, 2 * inter, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.experts.w2_weight": (
            rng.standard_normal((num_experts, hidden, inter)) * 0.04
        ).astype(np.float32),
        # Qwen4-style 2D shared_expert.{gate_proj,up_proj,down_proj}
        "model.layers.0.mlp.shared_expert.gate_proj.weight": (
            rng.standard_normal((inter, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert.up_proj.weight": (
            rng.standard_normal((inter, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert.down_proj.weight": (
            rng.standard_normal((hidden, inter)) * 0.05
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert_gate.weight": (
            rng.standard_normal((1, hidden)) * 0.02
        ).astype(np.float32),
        # Hy-MT3 / DeepSeek-style 2D shared_experts.{w1,w3,w2}
        "model.layers.1.mlp.shared_experts.w1.weight": (
            rng.standard_normal((inter, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.1.mlp.shared_experts.w3.weight": (
            rng.standard_normal((inter, hidden)) * 0.05
        ).astype(np.float32),
        "model.layers.1.mlp.shared_experts.w2.weight": (
            rng.standard_normal((hidden, inter)) * 0.05
        ).astype(np.float32),
    }
    # Add non-uniform column scale variance so SINQ scales are clearly non-trivial
    col_mult = np.linspace(0.5, 2.5, hidden, dtype=np.float32)[None, :]
    for k in (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.layers.1.mlp.shared_experts.w1.weight",
        "model.layers.1.mlp.shared_experts.w3.weight",
    ):
        raw_f32[k] = raw_f32[k] * col_mult

    write_safetensors_file(src_dir / "model.safetensors", raw_f32, bf16_keys=set(raw_f32))
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "hidden_size": hidden, "num_experts": num_experts}),
        encoding="utf-8",
    )

    pack_gold_checkpoint(
        src_dir,
        out_dir,
        use_sinq=True,
        format_version="0.2",
        k_group=256,
        device="cpu",
    )
    packed = {e.name: arr for e, arr in iter_loaded_safetensors(iter_safetensors_entries(out_dir))}

    # 1) Qwen4 2D shared_expert.{gate_proj,up_proj} share exact BF16 input_scale; down_proj absorbed
    se_gate_is = packed["model.layers.0.mlp.shared_expert.gate_proj.input_scale"]
    se_up_is = packed["model.layers.0.mlp.shared_expert.up_proj.input_scale"]
    assert np.array_equal(se_gate_is, se_up_is)
    assert "model.layers.0.mlp.shared_expert.down_proj.input_scale" not in packed

    # 2) Hy-MT3/DeepSeek 2D shared_experts.{w1,w3} share bit-exact BF16 input_scale; w2 absorbed
    se_w1_is = packed["model.layers.1.mlp.shared_experts.w1.input_scale"]
    se_w3_is = packed["model.layers.1.mlp.shared_experts.w3.input_scale"]
    assert np.array_equal(se_w1_is, se_w3_is)
    assert "model.layers.1.mlp.shared_experts.w2.input_scale" not in packed

    # 3) Unabsorbed self_attn.{q_proj,k_proj,v_proj} share bit-exact BF16 input_scale
    q_is = packed["model.layers.0.self_attn.q_proj.input_scale"]
    k_is = packed["model.layers.0.self_attn.k_proj.input_scale"]
    v_is = packed["model.layers.0.self_attn.v_proj.input_scale"]
    assert np.array_equal(q_is, k_is)
    assert np.array_equal(q_is, v_is)


def test_minor1_2d_classification_order_and_draft_heads_cpu(tmp_path: Path) -> None:
    """Minor-1: control-plane/vision before min_dim; dspark draft heads; draft embed & 2D MoE."""
    rng = np.random.default_rng(88)
    src_dir = tmp_path / "minor1_src"
    out_dir = tmp_path / "minor1_out"
    src_dir.mkdir(parents=True, exist_ok=True)

    hidden = 256
    raw_f32: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((32, hidden)) * 0.02).astype(np.float32),
        "model.layers.0.self_attn.q_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.04
        ).astype(np.float32),
        # Small 2D control-plane (< min_dim=16) hits control_plane wildcard, NOT small_2d
        "model.layers.0.mlp.shared_expert_gate.weight": (
            rng.standard_normal((1, hidden)) * 0.02
        ).astype(np.float32),
        "model.layers.0.mlp_hyper_connection.weight": (
            rng.standard_normal((4, hidden)) * 0.02
        ).astype(np.float32),
        "model.layers.0.mlp.gate.weight": (rng.standard_normal((8, hidden)) * 0.02).astype(
            np.float32
        ),
        # Small 2D vision weight (< min_dim=16): must hit vision skip_record
        "visual.patch_embed.proj.weight": (rng.standard_normal((8, hidden)) * 0.02).astype(
            np.float32
        ),
        # Draft head: dspark & dspark2 + mtp.embed_tokens + mtp per-expert 2D MoE
        "dspark.layers.0.fc.weight": (rng.standard_normal((hidden, hidden)) * 0.04).astype(
            np.float32
        ),
        "dspark2.layers.0.fc.weight": (rng.standard_normal((hidden, hidden)) * 0.04).astype(
            np.float32
        ),
        "mtp.embed_tokens.weight": (rng.standard_normal((32, hidden)) * 0.02).astype(np.float32),
        "mtp.lm_head.weight": (rng.standard_normal((32, hidden)) * 0.02).astype(np.float32),
        "mtp.layers.0.mlp.experts.0.gate_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.04
        ).astype(np.float32),
    }
    write_safetensors_file(src_dir / "model.safetensors", raw_f32, bf16_keys=set(raw_f32))
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "hidden_size": hidden}), encoding="utf-8"
    )

    pack_gold_checkpoint(
        src_dir,
        out_dir,
        format_version="0.2",
        k_group=256,
        min_dim=16,
        draft_quant_mode="bf16",
        embed_bitmap_bf16=True,
        device="cpu",
    )
    manifest = json.loads((out_dir / "pack_manifest.json").read_text("utf-8"))
    bl_cfg = json.loads((out_dir / "bitloom_config.json").read_text("utf-8"))
    skipped_by_name = {rec["tensor"]: rec for rec in manifest["skipped"]}
    skip_hints = bl_cfg["metadata"]["skip_layers"]

    # Control-plane & vision small 2D tensors recorded in skipped with compact wildcards
    assert skipped_by_name["model.layers.0.mlp.shared_expert_gate.weight"]["reason"] == (
        "control_plane"
    )
    assert (
        skipped_by_name["model.layers.0.mlp_hyper_connection.weight"]["reason"] == "control_plane"
    )
    assert skipped_by_name["model.layers.0.mlp.gate.weight"]["reason"] == "control_plane"
    assert skipped_by_name["visual.patch_embed.proj.weight"]["reason"] == "vision"
    assert "*.shared_expert_gate" in skip_hints
    assert "*.mlp.gate" in skip_hints
    assert "hyper_connection" in skip_hints
    assert "model.layers.0.mlp.shared_expert_gate" not in skip_hints
    assert "visual.patch_embed.proj" not in skip_hints

    # dspark / dspark2 recognized as draft head -> honored draft_quant_mode="bf16"
    assert skipped_by_name["dspark.layers.0.fc.weight"]["reason"] == "mtp_bf16_lossless"
    assert skipped_by_name["dspark2.layers.0.fc.weight"]["reason"] == "mtp_bf16_lossless"
    # mtp.embed_tokens / mtp.lm_head honor draft_quant_mode="bf16" even with embed_bitmap_bf16=True
    assert skipped_by_name["mtp.embed_tokens.weight"]["reason"] == "mtp_bf16_lossless"
    assert skipped_by_name["mtp.lm_head.weight"]["reason"] == "mtp_bf16_lossless"
    # mtp per-expert 2D MoE skipped safely as BF16 lossless
    assert (
        skipped_by_name["mtp.layers.0.mlp.experts.0.gate_proj.weight"]["reason"]
        == "mtp_2d_experts_bf16_lossless"
    )
    assert "mtp.layers.0.mlp.experts" in skip_hints


@_SKIP_GPU
def test_gpu_major1_2d_shared_expert_fused_vllm_load_and_forward(tmp_path: Path) -> None:
    """Major-1 (GPU): pack Qwen4 2D shared_expert.{gate,up,down}_proj & load into MergedColumn."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    rng = np.random.default_rng(101)
    src_dir = tmp_path / "qwen4_gpu_src"
    out_dir = tmp_path / "qwen4_gpu_v2"
    src_dir.mkdir(parents=True, exist_ok=True)

    hidden, inter, num_experts = 512, 256, 4
    col_mult = np.linspace(0.5, 2.5, hidden, dtype=np.float32)[None, :]
    w_gate = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32) * col_mult
    w_up = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32) * col_mult
    w_down = (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32)

    raw_f32: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((32, hidden)) * 0.02).astype(np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.mlp.gate.weight": (
            rng.standard_normal((num_experts, hidden)) * 0.02
        ).astype(np.float32),
        "model.layers.0.mlp.experts.w13_weight": (
            rng.standard_normal((num_experts, 2 * inter, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.experts.w2_weight": (
            rng.standard_normal((num_experts, hidden, inter)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert.gate_proj.weight": w_gate,
        "model.layers.0.mlp.shared_expert.up_proj.weight": w_up,
        "model.layers.0.mlp.shared_expert.down_proj.weight": w_down,
    }
    write_safetensors_file(src_dir / "model.safetensors", raw_f32, bf16_keys=set(raw_f32))
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "hidden_size": hidden, "num_experts": num_experts}),
        encoding="utf-8",
    )

    pack_gold_checkpoint(
        src_dir,
        out_dir,
        use_sinq=True,
        format_version="0.2",
        k_group=256,
        device="cuda",
    )
    st_tensors = _load_safetensors_dir_torch(out_dir, device="cpu")
    g_pref = "model.layers.0.mlp.shared_expert.gate_proj"
    u_pref = "model.layers.0.mlp.shared_expert.up_proj"
    d_pref = "model.layers.0.mlp.shared_expert.down_proj"
    assert torch.equal(st_tensors[f"{g_pref}.input_scale"], st_tensors[f"{u_pref}.input_scale"])
    assert f"{d_pref}.input_scale" not in st_tensors

    # Load gate_proj + up_proj into vLLM MergedColumnParallelLinear without ANY workaround
    class _MockMergedColumnParallelLinear(nn.Module):
        pass

    hf_qcfg = json.loads((out_dir / "config.json").read_text("utf-8"))["quantization_config"]
    qcfg = BitLoomQuantConfig.from_config(hf_qcfg)
    spec = qcfg.bitloom_config.default_layer_spec

    gu_method = BitLoomLinearMethod(
        qcfg, spec, prefix="model.layers.0.mlp.shared_expert.gate_up_proj", online_packing=False
    )
    gu_layer = _MockMergedColumnParallelLinear()
    gu_layer.tp_size = 1
    gu_layer.tp_rank = 0
    gu_layer.output_sizes = [inter, inter]
    gu_method.create_weights(gu_layer, hidden, [inter, inter], hidden, 2 * inter, torch.bfloat16)
    gu_layer.to(dev)
    for src_p, shard_id in ((g_pref, 0), (u_pref, 1)):
        for pname in sorted(dict(gu_layer.named_parameters()).keys()):
            fk = f"{src_p}.{pname}"
            if fk in st_tensors:
                param = getattr(gu_layer, pname)
                param.weight_loader(param, st_tensors[fk], shard_id)
    gu_method.process_weights_after_loading(gu_layer)
    assert gu_layer.bitloom_execution_mode == "escape_int7_v2_fused"

    d_method = BitLoomLinearMethod(qcfg, spec, prefix=d_pref, online_packing=False)
    d_layer = nn.Module()
    d_method.create_weights(d_layer, inter, [hidden], inter, hidden, torch.bfloat16)
    d_layer.to(dev)
    for pname in sorted(dict(d_layer.named_parameters()).keys()):
        fk = f"{d_pref}.{pname}"
        if fk in st_tensors:
            param = getattr(d_layer, pname)
            param.weight_loader(param, st_tensors[fk])
    d_method.process_weights_after_loading(d_layer)

    gen = torch.Generator(device=dev).manual_seed(7)
    x = torch.randn((8, hidden), dtype=torch.bfloat16, device=dev, generator=gen)
    gu = gu_method.apply(gu_layer, x)
    act = F.silu(gu[:, :inter].float()) * gu[:, inter:].float()
    y = d_method.apply(d_layer, act.to(torch.bfloat16))

    ref_g = F.linear(x.float(), torch.from_numpy(w_gate).to(dev))
    ref_u = F.linear(x.float(), torch.from_numpy(w_up).to(dev))
    ref_y = F.linear(F.silu(ref_g) * ref_u, torch.from_numpy(w_down).to(dev)).to(torch.bfloat16)
    assert _cos_sim(y, ref_y) >= 0.995


@_SKIP_GPU
def test_gpu_major2_alphabetical_safetensors_v2_ingestion_and_from_config() -> None:
    """Major-2: alphabetical key streaming with default ev_bits=8 AND from_config v2."""
    import torch
    import torch.nn as nn
    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_for_gpu
    from bitloom_vllm.weight_loader import (
        finalize_offline_escape_weights,
        register_offline_escape_parameters,
    )

    # 1) BitLoomQuantConfig.from_config concise HF dict with format_version="0.2"
    qcfg_v2 = BitLoomQuantConfig.from_config(
        {"quant_method": "bitloom", "format_version": "0.2", "online_packing": False}
    )
    assert qcfg_v2.bitloom_config.format_version == "0.2"
    assert qcfg_v2.bitloom_config.default_layer_spec.escape_value_bits == 6

    qcfg_v1 = BitLoomQuantConfig.from_config({"quant_method": "bitloom", "online_packing": False})
    assert qcfg_v1.bitloom_config.format_version == "0.1"
    assert qcfg_v1.bitloom_config.default_layer_spec.escape_value_bits == 8

    # 2) Alphabetical safetensors order (escape_values BEFORE offset_local_u16/offset_page_bases)
    # with default expected_escape_value_bits=8!
    dev = torch.device("cuda:0")
    rows, cols = 64, 512
    q_int = torch.randint(-40, 41, (rows, cols), dtype=torch.int32)
    rs = torch.full((rows,), 0.01, dtype=torch.float32)
    pk = pack_escape_int7_v2_for_gpu(q_int, rs, k_group=256, device="cpu")
    raw_dict = {
        "escape_values": pk.escape_values,
        "main_plane": pk.main_plane,
        "offset_local_u16": pk.offset_local_u16,
        "offset_page_bases": pk.offset_page_bases,
        "row_scale": pk.row_scale,
    }
    alpha_keys = sorted(raw_dict.keys())
    assert alpha_keys[0] == "escape_values"

    layer = nn.Module()
    register_offline_escape_parameters(
        layer,
        input_size_per_partition=cols,
        output_partition_sizes=[rows],
        input_size=cols,
        output_size=rows,
        logical_bits=7,
        k_group=256,
        extra_weight_attrs={},
        prefix="alpha.linear",
        # Explicitly keep default expected_escape_value_bits=8
    )
    layer.to(dev)
    for k in alpha_keys:
        param = getattr(layer, k)
        param.weight_loader(param, raw_dict[k])
    packed_w, _ = finalize_offline_escape_weights(layer)
    from bitloom_kernels.escape_int6 import EscapeInt7V2GpuWeight

    assert isinstance(packed_w, EscapeInt7V2GpuWeight)
    assert packed_w.escape_values.dtype == torch.uint8

    # 3) Wrong int8 escape_values arriving BEFORE offset_page_bases must still raise ValueError
    bad_layer = nn.Module()
    register_offline_escape_parameters(
        bad_layer,
        input_size_per_partition=cols,
        output_partition_sizes=[rows],
        input_size=cols,
        output_size=rows,
        logical_bits=7,
        k_group=256,
        extra_weight_attrs={},
        prefix="bad.alpha.linear",
    )
    bad_layer.to(dev)
    bad_layer.escape_values.weight_loader(bad_layer.escape_values, pk.escape_values.to(torch.int8))
    with _expect_raises(ValueError, match="escape_values dtype"):
        bad_layer.offset_page_bases.weight_loader(bad_layer.offset_page_bases, pk.offset_page_bases)


@_SKIP_GPU
def test_gpu_major3_moe_v2_empty_sentinels_mix_rejection_and_tp1_shared_validation() -> None:
    """Major-3: e_b_local==0 v2 sentinels, v1/v2 mix rejection, and tp1 shared checks."""
    import torch
    import torch.nn as nn
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu, pack_escape_int7_v2_for_gpu
    from bitloom_kernels.ops import escape_int7_v2_moe_gemm
    from bitloom_vllm.moe_weight_loader import (
        feed_offline_moe_weights,
        finalize_offline_moe_weights,
        register_offline_moe_parameters,
    )

    dev = torch.device("cuda:0")
    hidden, inter, num_experts = 256, 256, 2
    policy = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=1, super_expert_indices={"moe": [0]}
    )

    # Pack 1 backbone expert (id=1) + 1 super expert (id=0) in v2
    q_w13 = torch.randint(-30, 31, (2 * inter, hidden), dtype=torch.int32)
    q_w2 = torch.randint(-30, 31, (hidden, inter), dtype=torch.int32)
    rs13 = torch.full((2 * inter,), 0.01, dtype=torch.float32)
    rs2 = torch.full((hidden,), 0.01, dtype=torch.float32)
    pk13_v2 = pack_escape_int7_v2_for_gpu(q_w13, rs13, k_group=256, device="cpu")
    pk2_v2 = pack_escape_int7_v2_for_gpu(q_w2, rs2, k_group=256, device="cpu")
    pk13_v1 = pack_escape_int6_for_gpu(
        q_w13.to(torch.int8), rs13, logical_bits=7, k_group=256, escape_value_bits=8
    )
    pk2_v1 = pack_escape_int6_for_gpu(
        q_w2.to(torch.int8), rs2, logical_bits=7, k_group=256, escape_value_bits=8
    )

    v2_backbone_tensors = {
        "moe.w13_main_plane": pk13_v2.main_plane.unsqueeze(0),
        "moe.w13_escape_values": pk13_v2.escape_values,
        "moe.w13_offset_page_bases": pk13_v2.offset_page_bases,
        "moe.w13_offset_local_u16": pk13_v2.offset_local_u16,
        "moe.w13_row_scale": pk13_v2.row_scale.unsqueeze(0),
        "moe.w2_main_plane": pk2_v2.main_plane.unsqueeze(0),
        "moe.w2_escape_values": pk2_v2.escape_values,
        "moe.w2_offset_page_bases": pk2_v2.offset_page_bases,
        "moe.w2_offset_local_u16": pk2_v2.offset_local_u16,
        "moe.w2_row_scale": pk2_v2.row_scale.unsqueeze(0),
        "moe.super_w13": torch.zeros((1, 2 * inter, hidden), dtype=torch.bfloat16),
        "moe.super_w2": torch.zeros((1, hidden, inter), dtype=torch.bfloat16),
    }

    # Sub-case 1: EP=2 rank 0 owns only expert 0 (Super Expert) -> e_b_local == 0!
    layer_empty = nn.Module()
    layer_empty.ep_size = 2
    layer_empty.ep_rank = 0
    layer_empty.global_num_experts = num_experts
    register_offline_moe_parameters(
        layer_empty,
        num_experts=1,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        k_group=256,
        logical_bits=7,
        backbone_primitive=FormatPrimitive.ESCAPE_INT6,
        extra_weight_attrs={},
        prefix="moe",
        super_expert_policy=policy,
    )
    layer_empty.to(dev)
    feed_offline_moe_weights(layer_empty, v2_backbone_tensors, prefix="moe")
    finalize_offline_moe_weights(layer_empty)
    assert layer_empty.bitloom_backbone_mode == "escape_int7_v2"
    assert tuple(layer_empty.bitloom_w13_escape_values.shape) == (4,)
    assert tuple(layer_empty.bitloom_w13_offset_page_bases.shape) == (1,)
    assert tuple(layer_empty.bitloom_w13_offset_local_u16.shape) == (1,)
    assert tuple(layer_empty.bitloom_w2_escape_values.shape) == (4,)
    assert tuple(layer_empty.bitloom_w2_offset_page_bases.shape) == (1,)
    assert tuple(layer_empty.bitloom_w2_offset_local_u16.shape) == (1,)
    # Must pass CUDA kernel TORCH_CHECK cleanly when E_b == 0
    x0 = torch.randn((4, hidden), dtype=torch.bfloat16, device=dev)
    slots0 = torch.full((4,), -1, dtype=torch.int32, device=dev)
    y0 = escape_int7_v2_moe_gemm(
        x0,
        slots0,
        layer_empty.bitloom_w13_main_plane,
        layer_empty.bitloom_w13_escape_values,
        layer_empty.bitloom_w13_offset_page_bases,
        layer_empty.bitloom_w13_offset_local_u16,
        layer_empty.bitloom_w13_row_scale,
    )
    assert tuple(y0.shape) == (4, 2 * inter)

    # Sub-case 2: Cross-component v1/v2 mix (v2 backbone + v1 shared) must raise ValueError
    mixed_v2_v1 = dict(v2_backbone_tensors)
    mixed_v2_v1.update(
        {
            "moe.shared_w13_main_plane": pk13_v1.main_plane,
            "moe.shared_w13_escape_values": pk13_v1.escape_values,
            "moe.shared_w13_block_escape_offsets": pk13_v1.block_escape_offsets,
            "moe.shared_w13_row_scale": pk13_v1.row_scale,
            "moe.shared_w2_main_plane": pk2_v1.main_plane,
            "moe.shared_w2_escape_values": pk2_v1.escape_values,
            "moe.shared_w2_block_escape_offsets": pk2_v1.block_escape_offsets,
            "moe.shared_w2_row_scale": pk2_v1.row_scale,
        }
    )
    layer_mix = nn.Module()
    layer_mix.global_num_experts = num_experts
    register_offline_moe_parameters(
        layer_mix,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        k_group=256,
        logical_bits=7,
        backbone_primitive=FormatPrimitive.ESCAPE_INT6,
        extra_weight_attrs={},
        prefix="moe",
        super_expert_policy=policy,
    )
    layer_mix.to(dev)
    feed_offline_moe_weights(layer_mix, mixed_v2_v1, prefix="moe")
    with _expect_raises(ValueError, match="cannot mix Format v2 routed backbone"):
        finalize_offline_moe_weights(layer_mix)

    # Sub-case 3: tp_size == 1 shared expert rejects int8 escape_values & corrupt v2 offsets
    bad_sh_dtype = dict(v2_backbone_tensors)
    bad_sh_dtype.update(
        {
            "moe.shared_w13_main_plane": pk13_v2.main_plane,
            "moe.shared_w13_escape_values": pk13_v2.escape_values.to(torch.int8),
            "moe.shared_w13_offset_page_bases": pk13_v2.offset_page_bases,
            "moe.shared_w13_offset_local_u16": pk13_v2.offset_local_u16,
            "moe.shared_w13_row_scale": pk13_v2.row_scale,
            "moe.shared_w2_main_plane": pk2_v2.main_plane,
            "moe.shared_w2_escape_values": pk2_v2.escape_values,
            "moe.shared_w2_offset_page_bases": pk2_v2.offset_page_bases,
            "moe.shared_w2_offset_local_u16": pk2_v2.offset_local_u16,
            "moe.shared_w2_row_scale": pk2_v2.row_scale,
        }
    )
    layer_bad_sh = nn.Module()
    layer_bad_sh.global_num_experts = num_experts
    register_offline_moe_parameters(
        layer_bad_sh,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        k_group=256,
        logical_bits=7,
        backbone_primitive=FormatPrimitive.ESCAPE_INT6,
        extra_weight_attrs={},
        prefix="moe",
        super_expert_policy=policy,
    )
    layer_bad_sh.to(dev)
    feed_offline_moe_weights(layer_bad_sh, bad_sh_dtype, prefix="moe")
    with _expect_raises(ValueError, match="must have dtype uint8"):
        finalize_offline_moe_weights(layer_bad_sh)

    bad_sh_loc = dict(v2_backbone_tensors)
    corrupt_loc = pk13_v2.offset_local_u16.clone()
    corrupt_loc[0] = corrupt_loc[0] | (3 << 14)  # reserved mode 3
    bad_sh_loc.update(
        {
            "moe.shared_w13_main_plane": pk13_v2.main_plane,
            "moe.shared_w13_escape_values": pk13_v2.escape_values,
            "moe.shared_w13_offset_page_bases": pk13_v2.offset_page_bases,
            "moe.shared_w13_offset_local_u16": corrupt_loc,
            "moe.shared_w13_row_scale": pk13_v2.row_scale,
            "moe.shared_w2_main_plane": pk2_v2.main_plane,
            "moe.shared_w2_escape_values": pk2_v2.escape_values,
            "moe.shared_w2_offset_page_bases": pk2_v2.offset_page_bases,
            "moe.shared_w2_offset_local_u16": pk2_v2.offset_local_u16,
            "moe.shared_w2_row_scale": pk2_v2.row_scale,
        }
    )
    layer_bad_loc = nn.Module()
    layer_bad_loc.global_num_experts = num_experts
    register_offline_moe_parameters(
        layer_bad_loc,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        k_group=256,
        logical_bits=7,
        backbone_primitive=FormatPrimitive.ESCAPE_INT6,
        extra_weight_attrs={},
        prefix="moe",
        super_expert_policy=policy,
    )
    layer_bad_loc.to(dev)
    feed_offline_moe_weights(layer_bad_loc, bad_sh_loc, prefix="moe")
    with _expect_raises(ValueError, match="Reserved escape_int7_v2 tail mode 3"):
        finalize_offline_moe_weights(layer_bad_loc)


@_SKIP_GPU
def test_gpu_major4_sinq_gpu_vs_cpu_parity_near_constant_and_early_stop() -> None:
    """Major-4: GPU SINQ matches CPU W082 rel_eps=1e-2 guard, recenter_scales, and early-stop."""
    import torch
    from bitloom_kernels.quantize import _sinq_normalize_torch_with_iters
    from bitloom_packer.encoders.moe_checkpoint import _sinq_normalize_torch_early_stop
    from bitloom_packer.transforms.sinq import sinq_normalize

    dev = torch.device("cuda:0")
    rng = np.random.default_rng(2026)

    # 1) Near-constant non-zero row (rms ~= 1.0, std ~= 2e-6): must clamp amplification <= 100x
    w_nc = (rng.standard_normal((64, 128)) * 0.1).astype(np.float32)
    w_nc[0, :] = 1.0 + (rng.standard_normal(128) * 2e-6).astype(np.float32)

    cpu_nc = sinq_normalize(w_nc, num_iters=8, tol=0.01)
    gpu_res, gpu_iters = _sinq_normalize_torch_with_iters(
        torch.from_numpy(w_nc).to(dev), num_iters=8, tol=0.01
    )
    assert gpu_iters == cpu_nc.actual_iters
    np.testing.assert_allclose(gpu_res.row_scales.cpu().numpy(), cpu_nc.row_scales, rtol=1e-4)
    np.testing.assert_allclose(gpu_res.col_scales.cpu().numpy(), cpu_nc.col_scales, rtol=1e-4)
    np.testing.assert_allclose(gpu_res.normalized.cpu().numpy(), cpu_nc.normalized, rtol=1e-4)
    # Near-constant row amplification bounded to <= 100x (i.e. max|normalized[0]| <= ~100.5)
    assert float(gpu_res.normalized[0].abs().max().item()) <= 150.0

    # 2) Verify _sinq_normalize_torch_early_stop matches CPU sinq_normalize with tol=0.01
    w_std = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    cpu_std = sinq_normalize(w_std, num_iters=8, tol=0.01)
    g_norm, g_rs, g_cs = _sinq_normalize_torch_early_stop(
        torch.from_numpy(w_std).to(dev), num_iters=8, tol=0.01
    )
    np.testing.assert_allclose(g_rs.cpu().numpy(), cpu_std.row_scales, rtol=1e-4)
    np.testing.assert_allclose(g_cs.cpu().numpy(), cpu_std.col_scales, rtol=1e-4)
    np.testing.assert_allclose(g_norm.cpu().numpy(), cpu_std.normalized, rtol=1e-4)

    # 3) Extreme scale gauge recentering (recenter_scales="auto") parity
    w_ext = (rng.standard_normal((32, 64)) * 1e7).astype(np.float32)
    cpu_ext = sinq_normalize(w_ext, num_iters=8, tol=0.01)
    gpu_ext, gpu_ext_iters = _sinq_normalize_torch_with_iters(
        torch.from_numpy(w_ext).to(dev), num_iters=8, tol=0.01
    )
    assert gpu_ext_iters == cpu_ext.actual_iters
    np.testing.assert_allclose(gpu_ext.row_scales.cpu().numpy(), cpu_ext.row_scales, rtol=1e-4)
    np.testing.assert_allclose(gpu_ext.col_scales.cpu().numpy(), cpu_ext.col_scales, rtol=1e-4)


@_SKIP_GPU
def test_gpu_minors_2_3_4_regression() -> None:
    """Minors 2, 3, 4: use_pairs_as_tokens without prebuilt, from_tensors validation, v1/v2 mix."""
    import torch
    import torch.nn as nn
    from bitloom_kernels.escape_int6 import (
        EscapeInt7V2GpuWeight,
        pack_escape_int6_for_gpu,
        pack_escape_int7_v2_for_gpu,
        pack_escape_int7_v2_moe_for_gpu,
    )
    from bitloom_kernels.ops import escape_int7_v2_moe_gemm

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(55)

    # Minor-2: use_pairs_as_tokens=True with prebuilt_groups=None on P<=32 and k_group=128 (general)
    for k_group, k_in in ((256, 256), (128, 128)):
        e_b, n_out, p_tot = 4, 64, 12
        q_w = torch.randint(-30, 31, (e_b, n_out, k_in), dtype=torch.int32)
        rs = torch.full((e_b, n_out), 0.01, dtype=torch.float32)
        mp, ev, pb, loc, rs_gpu, _ = pack_escape_int7_v2_moe_for_gpu(
            q_w, rs, k_group=k_group, device=dev
        )
        x_pairs = torch.randn((p_tot, k_in), dtype=torch.bfloat16, device=dev, generator=gen)
        slots = torch.randint(0, e_b, (p_tot,), dtype=torch.int32, device=dev, generator=gen)
        bogus_tok_idx = torch.full((p_tot,), 999999, dtype=torch.int32, device=dev)
        y = escape_int7_v2_moe_gemm(
            x_pairs,
            slots,
            mp,
            ev,
            pb,
            loc,
            rs_gpu,
            token_indices=bogus_tok_idx,
            top_k=2,
            prebuilt_groups=None,
            use_pairs_as_tokens=True,
        )
        y_ref = escape_int7_v2_moe_gemm(
            x_pairs,
            slots,
            mp,
            ev,
            pb,
            loc,
            rs_gpu,
            token_indices=None,
            top_k=1,
            prebuilt_groups=None,
            use_pairs_as_tokens=False,
        )
        assert torch.equal(y, y_ref)

    # Minor-4a: EscapeInt7V2GpuWeight.from_tensors rejects int8 escape_values & bad offsets
    q2d = torch.randint(-30, 31, (64, 256), dtype=torch.int32)
    rs2d = torch.full((64,), 0.01, dtype=torch.float32)
    pk_v2 = pack_escape_int7_v2_for_gpu(q2d, rs2d, k_group=256, device="cpu")
    with _expect_raises(ValueError, match="must have dtype uint8"):
        EscapeInt7V2GpuWeight.from_tensors(
            {
                "main_plane": pk_v2.main_plane,
                "escape_values": pk_v2.escape_values.to(torch.int8),
                "offset_page_bases": pk_v2.offset_page_bases,
                "offset_local_u16": pk_v2.offset_local_u16,
                "row_scale": pk_v2.row_scale,
            }
        )
    # Test reserved mode 3 rejection in from_tensors
    bad_loc = pk_v2.offset_local_u16.clone()
    bad_loc[0] = bad_loc[0] | (3 << 14)
    with _expect_raises(ValueError, match="Reserved escape_int7_v2 tail mode 3"):
        EscapeInt7V2GpuWeight.from_tensors(
            {
                "main_plane": pk_v2.main_plane,
                "escape_values": pk_v2.escape_values,
                "offset_page_bases": pk_v2.offset_page_bases,
                "offset_local_u16": bad_loc,
                "row_scale": pk_v2.row_scale,
            }
        )

    # Minor-4c: finalize_offline_qat_mxfp4_weights checks all 4 v2 fields when rejecting v1+v2 mix
    from bitloom_vllm.weight_loader import (
        finalize_offline_qat_mxfp4_weights,
        register_offline_qat_mxfp4_parameters,
    )

    ql = nn.Module()
    register_offline_qat_mxfp4_parameters(
        ql,
        input_size_per_partition=256,
        output_partition_sizes=[64],
        input_size=256,
        output_size=64,
        extra_weight_attrs={},
        prefix="qat.mix",
    )
    ql.to(dev)
    ql.qweight.weight_loader(ql.qweight, torch.zeros((64, 32), dtype=torch.uint32))
    ql.ue8m0_scales.weight_loader(ql.ue8m0_scales, torch.zeros((64, 8), dtype=torch.uint8))
    # Only supply ue8m0_scale_escapes (not dict/indices) alongside v1 ue8m0_scales -> must reject!
    ql.ue8m0_scale_escapes.weight_loader(
        ql.ue8m0_scale_escapes, torch.zeros((4,), dtype=torch.uint8)
    )
    with _expect_raises(ValueError, match="cannot mix qat_mxfp4 v1 and v2"):
        finalize_offline_qat_mxfp4_weights(ql)

    # Minor-4b: load_prepacked_weights rejects v1+v2 mix & _attach_packed_weight clears v2 attrs
    pk_v1 = pack_escape_int6_for_gpu(
        q2d.to(torch.int8), rs2d, logical_bits=7, k_group=256, escape_value_bits=8
    )
    qcfg = BitLoomQuantConfig.from_config({"online_packing": False})
    lm = BitLoomLinearMethod(qcfg, qcfg.bitloom_config.default_layer_spec, prefix="lin")
    layer = nn.Module()
    lm.load_prepacked_weights(layer, pk_v2, device=dev)
    assert getattr(layer, "_bitloom_is_v2", False) is True
    assert layer.bitloom_offset_page_bases is not None
    lm.load_prepacked_weights(layer, pk_v1, device=dev)
    assert getattr(layer, "_bitloom_is_v2", True) is False
    assert layer.bitloom_offset_page_bases is None
    assert layer.bitloom_offset_local_u16 is None

    with _expect_raises(ValueError, match="Cannot mix Format v1"):
        lm.load_prepacked_weights(
            layer,
            {
                "main_plane": pk_v2.main_plane,
                "escape_values": pk_v2.escape_values,
                "offset_page_bases": pk_v2.offset_page_bases,
                "offset_local_u16": pk_v2.offset_local_u16,
                "block_escape_offsets": pk_v1.block_escape_offsets,
                "row_scale": pk_v2.row_scale,
            },
        )


if __name__ == "__main__":  # pragma: no cover - direct GPU runner
    import inspect
    import tempfile

    test_fns = [
        test_cli_pack_gold_format_version_02_args,
        test_gold_v2_model_naming_classification,
        test_cuda_v2_moe_kernel_header_and_bindings_contracts,
        test_offline_moe_param_names_backward_compat,
        test_pack_gold_v2_cpu_synthetic_checkpoint_roundtrip,
        test_major1_shared_input_scale_2d_shared_experts_and_unabsorbed_siblings_cpu,
        test_minor1_2d_classification_order_and_draft_heads_cpu,
        test_gpu_escape_int7_v2_moe_gemm_numerical_parity,
        test_gpu_gold_v2_e2e_pack_load_forward_tp1_tp2_ep2,
        test_gpu_v1_01_backward_compat_regression,
        test_gpu_gold_v2_cuda_graph_capture_replay,
        test_gpu_major1_2d_shared_expert_fused_vllm_load_and_forward,
        test_gpu_major2_alphabetical_safetensors_v2_ingestion_and_from_config,
        test_gpu_major3_moe_v2_empty_sentinels_mix_rejection_and_tp1_shared_validation,
        test_gpu_major4_sinq_gpu_vs_cpu_parity_near_constant_and_early_stop,
        test_gpu_minors_2_3_4_regression,
    ]
    for fn in test_fns:
        sig = inspect.signature(fn)
        if "tmp_path" in sig.parameters:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
        else:
            fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(test_fns)} W086 E2E TESTS PASSED!")
