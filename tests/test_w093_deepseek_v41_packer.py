"""Pure-CPU 0-ULP roundtrip tests for W093 DeepSeek-V4.1 hybrid streaming Gold v2 packer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    FORMAT_VERSION_V2,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_MAIN_PLANE,
    BitLoomConfig,
    FormatPrimitive,
)
from bitloom_packer.cli import build_parser, validate_cli_args  # noqa: E402
from bitloom_packer.cli import main as cli_main  # noqa: E402
from bitloom_packer.encoders.deepseek_v41_checkpoint import (  # noqa: E402
    DEEPSEEK_V41_LOSSLESS_RECIPE,
    DeepSeekV41WorkUnit,
    is_deepseek_v41_hybrid_checkpoint,
    pack_deepseek_v41_checkpoint,
    unpack_deepseek_v41_bf16_v2,
    unpack_deepseek_v41_mxfp4_v2,
    unpack_deepseek_v41_mxfp8,
)
from bitloom_packer.encoders.moe_checkpoint import pack_gold_checkpoint  # noqa: E402
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    decode_fp8_e8m0_bytes,
    decode_safetensor_bytes,
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    load_safetensor_raw_slice,
    write_safetensors_file,
)


def _realistic_bf16_u16(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Generate realistic BF16 bit patterns (heavy-tail normal + edge cases)."""
    w = (rng.standard_normal(shape).astype(np.float32) * 0.04).astype(np.float32)
    u32 = w.view(np.uint32)
    u16 = (u32 >> np.uint32(16)).astype(np.uint16)
    if u16.size >= 8:
        flat = u16.ravel()
        flat[0] = np.uint16(0x0000)  # +0.0
        flat[1] = np.uint16(0x8000)  # -0.0
        flat[2] = np.uint16(0x0001)  # smallest positive subnormal
        flat[3] = np.uint16(0x7FC0)  # quiet NaN
    return np.ascontiguousarray(u16, dtype=np.uint16)


def _realistic_fp8_u8(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Generate realistic skewed FP8 E4M3 codes plus full 0..255 edge-case coverage."""
    # Skewed exponents around 6..8 (typical normal weights) so bitmap_fp8 compresses well.
    signs = rng.integers(0, 2, size=shape, dtype=np.uint8) << np.uint8(7)
    exps = rng.choice(
        np.array([5, 6, 7, 8, 9, 4, 10], dtype=np.uint8),
        size=shape,
        p=[0.18, 0.34, 0.28, 0.12, 0.04, 0.02, 0.02],
    ) << np.uint8(3)
    mants = rng.integers(0, 8, size=shape, dtype=np.uint8)
    out = (signs | exps | mants).astype(np.uint8)
    if out.size >= 256:
        # Guarantee all 256 possible FP8 E4M3 byte codes (including +-0, subnormals, NaNs) appear.
        out.ravel()[:256] = np.arange(256, dtype=np.uint8)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _realistic_ue8m0(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Generate realistic concentrated UE8M0 scales (high Top-7 hit rate + rare escapes)."""
    vals = rng.choice(
        np.array([120, 121, 122, 123, 124, 125, 126, 118, 128, 0, 255], dtype=np.uint8),
        size=shape,
        p=[0.14, 0.22, 0.26, 0.18, 0.09, 0.05, 0.03, 0.01, 0.01, 0.005, 0.005],
    )
    return np.ascontiguousarray(vals, dtype=np.uint8)


def _build_synthetic_deepseek_v41_checkpoint(
    model_dir: Path,
    *,
    seed: int = 2026,
) -> dict[str, tuple[str, np.ndarray]]:
    """Create a multi-shard synthetic DeepseekV41ForCausalLM checkpoint with all dtypes/roles.

    Returns ``{tensor_name: (st_dtype, raw_typed_numpy_array)}`` for exact 0-ULP verification.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Shard 1: Throat BF16 (embed, head, dspark, vision, aligner) + small control plane.
    shard1_arrays: dict[str, np.ndarray] = {
        "embed.weight": _realistic_bf16_u16(rng, (64, 256)),
        "head.weight": _realistic_bf16_u16(rng, (64, 256)),
        "dspark.main_proj.weight": _realistic_bf16_u16(rng, (64, 256)),
        "dspark.markov.embed.weight": _realistic_bf16_u16(rng, (64, 128)),
        "dspark.confidence.proj.weight": rng.standard_normal((1, 256)).astype(np.float32),
        "vision.blocks.0.attn.wqkv.weight": _realistic_bf16_u16(rng, (96, 128)),
        "vision.blocks.0.attn.wqkv.bias": _realistic_bf16_u16(rng, (96,)),
        "vision.blocks.0.norm1.weight": _realistic_bf16_u16(rng, (128,)),
        "aligner.w1.weight": _realistic_bf16_u16(rng, (64, 128)),
        "image_start": _realistic_bf16_u16(rng, (256,)),
        "image_end": _realistic_bf16_u16(rng, (256,)),
    }
    shard1_overrides = {k: "BF16" for k, v in shard1_arrays.items() if v.dtype == np.uint16}

    # Shard 2: Layer 0 — 2D MXFP4 experts (I8 + F8_E8M0), MXFP8 MLA/Shared/Indexer, Control Plane.
    shard2_arrays: dict[str, np.ndarray] = {}
    shard2_overrides: dict[str, str] = {}
    for exp_idx in range(2):
        for proj, rows, cols in (("w1", 64, 1024), ("w2", 64, 512), ("w3", 64, 1024)):
            w_u8 = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
            s_u8 = _realistic_ue8m0(rng, (rows, cols // 32))
            wk = f"layers.0.ffn.experts.{exp_idx}.{proj}.weight"
            sk = f"layers.0.ffn.experts.{exp_idx}.{proj}.scale"
            shard2_arrays[wk] = w_u8.view(np.int8)
            shard2_arrays[sk] = s_u8
            shard2_overrides[sk] = "F8_E8M0"

    for name, rows, cols in (
        ("layers.0.attn.wq_a", 64, 256),
        ("layers.0.attn.wq_b", 128, 256),
        ("layers.0.attn.wkv", 64, 256),
        ("layers.0.attn.wo_a", 64, 256),
        ("layers.0.attn.wo_b", 64, 256),
        ("layers.0.attn.indexer.wq_b", 64, 128),
        ("layers.0.ffn.shared_experts.w1", 64, 256),
        ("layers.0.ffn.shared_experts.w2", 64, 256),
    ):
        wk = f"{name}.weight"
        sk = f"{name}.scale"
        shard2_arrays[wk] = _realistic_fp8_u8(rng, (rows, cols))
        shard2_overrides[wk] = "F8_E4M3"
        shard2_arrays[sk] = _realistic_ue8m0(rng, (rows // 32, cols // 32))
        shard2_overrides[sk] = "F8_E8M0"

    # Layer 0 control plane (must pass through untouched).
    shard2_arrays["layers.0.hc_attn_fn"] = rng.standard_normal((24, 256)).astype(np.float32)
    shard2_arrays["layers.0.hc_attn_base"] = rng.standard_normal((24,)).astype(np.float32)
    shard2_arrays["layers.0.hc_attn_scale"] = rng.standard_normal((3,)).astype(np.float32)
    shard2_arrays["layers.0.attn.attn_sink"] = rng.standard_normal((16,)).astype(np.float32)
    shard2_arrays["layers.0.ffn.gate.weight"] = _realistic_bf16_u16(rng, (32, 256))
    shard2_overrides["layers.0.ffn.gate.weight"] = "BF16"
    shard2_arrays["layers.0.ffn.gate.bias"] = rng.standard_normal((32,)).astype(np.float32)
    shard2_arrays["layers.0.ffn.gate.bias_vl"] = rng.standard_normal((32,)).astype(np.float32)
    shard2_arrays["layers.0.attn_norm.weight"] = _realistic_bf16_u16(rng, (256,))
    shard2_overrides["layers.0.attn_norm.weight"] = "BF16"
    shard2_arrays["layers.0.attn.compressor.wkv.weight"] = _realistic_bf16_u16(rng, (64, 256))
    shard2_overrides["layers.0.attn.compressor.wkv.weight"] = "BF16"
    shard2_arrays["layers.0.attn.indexer.wk.weight"] = _realistic_bf16_u16(rng, (32, 64))
    shard2_overrides["layers.0.attn.indexer.wk.weight"] = "BF16"

    # Shard 3: 3D batched MXFP4 experts + MXFP8 Engram table (per-row UE8M0) +
    # HF-style weight_scale_inv F32 MXFP8 + MTP MXFP4 expert.
    shard3_arrays: dict[str, np.ndarray] = {}
    shard3_overrides: dict[str, str] = {}

    w3d_u8 = rng.integers(0, 256, size=(4, 32, 512), dtype=np.uint8)
    s3d_u8 = _realistic_ue8m0(rng, (4, 32, 32))
    shard3_arrays["model.layers.1.mlp.experts.gate_up_proj"] = w3d_u8.view(np.int8)
    shard3_arrays["model.layers.1.mlp.experts.gate_up_proj_scale"] = s3d_u8
    shard3_overrides["model.layers.1.mlp.experts.gate_up_proj_scale"] = "F8_E8M0"

    # Engram MXFP8 table (192 rows x 256 cols, per-row group_32 UE8M0 scale [192, 8]).
    shard3_arrays["layers.1.engram.embed.weight"] = _realistic_fp8_u8(rng, (192, 256))
    shard3_overrides["layers.1.engram.embed.weight"] = "F8_E4M3"
    shard3_arrays["layers.1.engram.embed.scale"] = _realistic_ue8m0(rng, (192, 8))
    shard3_overrides["layers.1.engram.embed.scale"] = "F8_E8M0"
    shard3_arrays["layers.1.engram.q_weight"] = _realistic_bf16_u16(rng, (4, 256))
    shard3_overrides["layers.1.engram.q_weight"] = "BF16"

    # HF-style FP8 with F32 weight_scale_inv.
    shard3_arrays["model.layers.1.self_attn.q_proj.weight"] = _realistic_fp8_u8(rng, (64, 256))
    shard3_overrides["model.layers.1.self_attn.q_proj.weight"] = "F8_E4M3"
    shard3_arrays["model.layers.1.self_attn.q_proj.weight_scale_inv"] = rng.uniform(
        0.01, 2.0, size=(2, 8)
    ).astype(np.float32)

    # MTP MXFP4 expert (must go to qat_mxfp4_v2, never escape_int7).
    mtp_w = rng.integers(0, 256, size=(32, 256), dtype=np.uint8)
    mtp_s = _realistic_ue8m0(rng, (32, 16))
    shard3_arrays["mtp.0.ffn.experts.0.w1.weight"] = mtp_w.view(np.int8)
    shard3_arrays["mtp.0.ffn.experts.0.w1.scale"] = mtp_s
    shard3_overrides["mtp.0.ffn.experts.0.w1.scale"] = "F8_E8M0"

    shards = [
        ("model-00001-of-00003.safetensors", shard1_arrays, shard1_overrides),
        ("model-00002-of-00003.safetensors", shard2_arrays, shard2_overrides),
        ("model-00003-of-00003.safetensors", shard3_arrays, shard3_overrides),
    ]
    weight_map: dict[str, str] = {}
    ground_truth: dict[str, tuple[str, np.ndarray]] = {}
    total_size = 0

    for shard_name, arrays, overrides in shards:
        shard_path = model_dir / shard_name
        write_safetensors_file(shard_path, arrays, dtype_overrides=overrides)
        for name, arr in arrays.items():
            weight_map[name] = shard_name
            st_dtype = overrides.get(name)
            if st_dtype is None:
                st_dtype = {
                    np.dtype(np.int8): "I8",
                    np.dtype(np.uint8): "U8",
                    np.dtype(np.float32): "F32",
                }[arr.dtype]
            ground_truth[name] = (st_dtype, arr.copy())
            total_size += int(arr.nbytes)

    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_size},
                "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hf_config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 64,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "n_routed_experts": 4,
            "engram_layer_ids": [1],
            "num_nextn_predict_layers": 1,
            "dspark_markov_rank": 128,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        '{"model_max_length": 4096}\n', encoding="utf-8"
    )
    return ground_truth


def _load_all_output_tensors(
    out_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, SafetensorEntry]]:
    """Read every packed tensor in ``out_dir`` preserving exact raw bit representations."""
    entries = list(iter_safetensors_entries(out_dir))
    arrays: dict[str, np.ndarray] = {}
    by_name: dict[str, SafetensorEntry] = {}
    for entry in entries:
        by_name[entry.name] = entry
        raw = load_safetensor_raw_bytes(entry)
        dt = entry.dtype
        if dt in ("U8", "F8_E4M3", "F8_E8M0"):
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(entry.shape).copy()
        elif dt == "I8":
            arr = np.frombuffer(raw, dtype=np.int8).reshape(entry.shape).copy()
        elif dt in ("U16", "BF16"):
            arr = np.frombuffer(raw, dtype="<u2").reshape(entry.shape).copy()
        elif dt == "U32":
            arr = np.frombuffer(raw, dtype="<u4").reshape(entry.shape).copy()
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(entry.shape).copy()
        else:
            raise ValueError(f"Unexpected output dtype {dt} for {entry.name}")
        arrays[entry.name] = arr
    return arrays, by_name


def test_safetensors_f8_e8m0_and_raw_slice_roundtrip(tmp_path: Path) -> None:
    """Verify F8_E8M0 safetensors read/write/decode and bounded raw slice reading."""
    all_u8 = np.arange(256, dtype=np.uint8).reshape(16, 16)
    st_path = tmp_path / "e8m0.safetensors"
    write_safetensors_file(
        st_path,
        {"scales": all_u8},
        dtype_overrides={"scales": "F8_E8M0"},
    )
    entries = list(iter_safetensors_entries(st_path))
    assert len(entries) == 1
    entry = entries[0]
    assert entry.dtype == "F8_E8M0"
    assert entry.shape == (16, 16)

    raw = load_safetensor_raw_bytes(entry)
    assert np.array_equal(np.frombuffer(raw, dtype=np.uint8).reshape(16, 16), all_u8)

    # Bounded slice for rows 4..8
    sliced = load_safetensor_raw_slice(entry, 4 * 16, 4 * 16)
    assert np.array_equal(np.frombuffer(sliced, dtype=np.uint8).reshape(4, 16), all_u8[4:8])
    with pytest.raises(ValueError, match="out of bounds"):
        load_safetensor_raw_slice(entry, 250, 16)

    # Exact float32 decoding for all 256 UE8M0 codes (0 -> 2^-127, 1..254 -> 2^(e-127), 255 -> NaN)
    f32 = decode_safetensor_bytes(raw, "F8_E8M0", (16, 16))
    assert np.array_equal(f32[:-1, :], decode_fp8_e8m0_bytes(raw, (16, 16))[:-1, :])
    flat = f32.ravel()
    assert flat[0] == np.float32(2.0**-127)
    assert flat[127] == np.float32(1.0)
    assert flat[128] == np.float32(2.0)
    assert flat[126] == np.float32(0.5)
    assert np.isnan(flat[255])


def test_deepseek_v41_detection_and_cli_validation(tmp_path: Path) -> None:
    """Verify V4.1 detection, zero-double-quant v1 refusal, and CLI --recipe validation."""
    src_dir = tmp_path / "v41_src"
    _build_synthetic_deepseek_v41_checkpoint(src_dir)
    assert is_deepseek_v41_hybrid_checkpoint(src_dir)

    # Pure BF16 non-V4.1 checkpoint must NOT false-positive.
    bf16_dir = tmp_path / "plain_bf16"
    bf16_dir.mkdir()
    write_safetensors_file(
        bf16_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": np.ones((32, 32), dtype=np.float32)},
        bf16_keys={"model.layers.0.self_attn.q_proj.weight"},
    )
    (bf16_dir / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}\n')
    assert not is_deepseek_v41_hybrid_checkpoint(bf16_dir)

    # Refusing format_version="0.1" on hybrid V4.1 prevents accidental lossy double-quantization.
    with pytest.raises(ValueError, match="refusing lossy escape_int"):
        pack_gold_checkpoint(src_dir, tmp_path / "out_v1_fail", format_version="0.1", device="cpu")

    # CLI validation checks.
    parser = build_parser()
    bad_args = parser.parse_args(
        [
            "pack-gold",
            str(src_dir),
            "--output-dir",
            str(tmp_path / "cli_bad"),
            "--format-version",
            "0.1",
            "--recipe",
            DEEPSEEK_V41_LOSSLESS_RECIPE,
        ]
    )
    with pytest.raises(ValueError, match="requires --format-version 0.2"):
        validate_cli_args(bad_args)

    ok_args = parser.parse_args(
        [
            "pack-gold",
            str(src_dir),
            "--output-dir",
            str(tmp_path / "cli_ok"),
            "--format-version",
            "0.2",
            "--recipe",
            DEEPSEEK_V41_LOSSLESS_RECIPE,
            "--logical-bits",
            "6",
        ]
    )
    validate_cli_args(ok_args)


@pytest.mark.parametrize("recipe_arg", ["auto", DEEPSEEK_V41_LOSSLESS_RECIPE])
def test_deepseek_v41_end_to_end_zero_ulp_pack_gold(
    tmp_path: Path,
    recipe_arg: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end CLI `pack-gold --format-version 0.2`: 0 escape_int7 + 100% 0-ULP roundtrip."""
    src_dir = tmp_path / "src_v41"
    out_dir = tmp_path / f"out_v41_{recipe_arg}"
    gt = _build_synthetic_deepseek_v41_checkpoint(src_dir)

    argv = [
        "pack-gold",
        str(src_dir),
        "--output-dir",
        str(out_dir),
        "--format-version",
        "0.2",
        "--recipe",
        recipe_arg,
        "--device",
        "cpu",
    ]
    rc = cli_main(argv)
    assert rc == 0
    cli_manifest = json.loads(capsys.readouterr().out)

    # 1. Required metadata files exist and conform to Gold v2 lossless contract.
    cfg_data = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    bl_data = json.loads((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((out_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    idx_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert manifest == cli_manifest
    assert (out_dir / "tokenizer_config.json").is_file()

    assert cfg_data["quantization_config"]["format_version"] == FORMAT_VERSION_V2
    assert cfg_data["quantization_config"]["gold_version"] == "2.0"
    assert cfg_data["quantization_config"]["lossless_transcode"] is True
    assert cfg_data["quantization_config"]["engram_layer_ids"] == [1]

    bl_cfg = BitLoomConfig.from_dict(bl_data)
    assert bl_cfg.format_version == FORMAT_VERSION_V2
    assert bl_cfg.default_layer_spec.primitive is FormatPrimitive.QAT_MXFP4
    assert bl_cfg.metadata["gold_version"] == "2.0"
    assert bl_cfg.metadata["lossless_transcode"] is True
    assert bl_cfg.metadata["packed_escape_int7_layers"] == 0

    # 2. Zero tensors sent to lossy escape_int7_v2!
    out_arrays, out_entries = _load_all_output_tensors(out_dir)
    assert manifest["summary"]["packed_escape_int7_layers"] == 0
    assert manifest["summary"]["primitives"]["escape_int7_v2"]["layers"] == 0
    assert not any(
        k.endswith(f".{TENSOR_SUFFIX_MAIN_PLANE}") or k.endswith(f".{TENSOR_SUFFIX_ESCAPE_VALUES}")
        for k in out_arrays
    )

    # 3. Exact byte accounting: GPU resident vs Host-offload Engram + disjoint shards.
    summary = manifest["summary"]
    disk_payload_bytes = sum(
        int(e.data_offsets[1] - e.data_offsets[0]) for e in out_entries.values()
    )
    assert summary["total_checkpoint_tensor_bytes"] == disk_payload_bytes
    assert idx_data["metadata"]["total_size"] == disk_payload_bytes
    assert summary["gpu_resident_bytes"] > 0
    assert summary["host_offload_engram_bytes"] > 0
    assert (
        summary["gpu_resident_bytes"] + summary["host_offload_engram_bytes"]
        == summary["total_checkpoint_tensor_bytes"]
    )

    gpu_shards = set(manifest["gpu_resident_shards"])
    engram_shards = set(manifest["host_offload_engram_shards"])
    assert gpu_shards and engram_shards
    assert gpu_shards.isdisjoint(engram_shards)
    for engram_rec in manifest["host_offload_engram_layers"]:
        prefix = engram_rec["prefix"]
        matched_keys = [k for k in idx_data["weight_map"] if k.startswith(f"{prefix}.")]
        assert matched_keys
        for k in matched_keys:
            assert idx_data["weight_map"][k] in engram_shards

    # Compression actually saved bytes on skewed weights.
    assert summary["qat_mxfp4_effective_bpw"] < 4.25
    assert summary["bitmap_fp8_gpu_effective_bpw"] < 8.0
    assert summary["bitmap_fp8_engram_effective_bpw"] < 8.25
    assert summary["bitmap_bf16_effective_bpw"] < 16.0
    assert summary["overall_compression_ratio"] > 1.0

    # 4. 100% 0-ULP bit-exact verification across ALL 2D & 3D MXFP4 experts!
    assert summary["packed_qat_mxfp4_layers"] == 8  # 6 layer0 2D + 1 layer1 3D + 1 mtp 2D
    assert summary["packed_qat_mxfp4_experts"] == 11  # 6 + 4 + 1
    for rec in manifest["qat_mxfp4_layers"]:
        src_w_name = rec["source_weight"]
        src_s_name = rec["source_scale"]
        ref_w_u8 = gt[src_w_name][1].view(np.uint8)
        ref_s_u8 = gt[src_s_name][1].view(np.uint8)
        if rec["is_3d_batched"]:
            num_e, rows, cols = rec["shape"]
            assert num_e == 4
            for e_idx, exp_prefix in enumerate(rec["expert_prefixes"]):
                dec_w, dec_s = unpack_deepseek_v41_mxfp4_v2(
                    out_arrays, exp_prefix, rows=rows, cols=cols
                )
                assert np.array_equal(dec_w, ref_w_u8[e_idx]), (
                    f"3D MXFP4 weight mismatch {exp_prefix}"
                )
                assert np.array_equal(dec_s, ref_s_u8[e_idx]), (
                    f"3D MXFP4 scale mismatch {exp_prefix}"
                )
        else:
            rows, cols = rec["shape"]
            dec_w, dec_s = unpack_deepseek_v41_mxfp4_v2(
                out_arrays, rec["prefix"], rows=rows, cols=cols
            )
            assert np.array_equal(dec_w, ref_w_u8), f"2D MXFP4 weight mismatch {rec['prefix']}"
            assert np.array_equal(dec_s, ref_s_u8), f"2D MXFP4 scale mismatch {rec['prefix']}"

    # 5. 100% 0-ULP bit-exact verification across ALL MXFP8 layers (MLA/Shared/Indexer/Engram).
    assert summary["packed_bitmap_fp8_gpu_layers"] == 9
    assert summary["packed_bitmap_fp8_engram_layers"] == 1
    for rec in manifest["bitmap_fp8_layers"]:
        rows, cols = rec["shape"]
        dec_fp8, dec_sc = unpack_deepseek_v41_mxfp8(
            out_arrays, rec["prefix"], rows=rows, cols=cols, k_group=rec["k_group"]
        )
        ref_fp8 = gt[rec["source_weight"]][1]
        assert np.array_equal(dec_fp8, ref_fp8), f"MXFP8 code mismatch {rec['prefix']}"
        assert dec_sc is not None
        ref_sc = gt[rec["source_scale"]][1]
        assert np.array_equal(dec_sc, ref_sc), f"MXFP8 scale mismatch {rec['prefix']}"
        # Native dtype preserved (F8_E8M0 stays F8_E8M0; F32 stays F32).
        out_sc_entry = out_entries[rec["output_scale_key"]]
        assert out_sc_entry.dtype == gt[rec["source_scale"]][0]

    # 6. 100% 0-ULP bit-exact verification across ALL BF16 throat/draft/vision layers!
    expected_bf16_prefixes = {
        "embed",
        "head",
        "dspark.main_proj",
        "dspark.markov.embed",
        "vision.blocks.0.attn.wqkv",
        "aligner.w1",
    }
    actual_bf16_prefixes = {r["prefix"] for r in manifest["bitmap_bf16_layers"]}
    assert actual_bf16_prefixes == expected_bf16_prefixes
    for rec in manifest["bitmap_bf16_layers"]:
        rows, cols = rec["shape"]
        dec_u16 = unpack_deepseek_v41_bf16_v2(
            out_arrays, rec["prefix"], rows=rows, cols=cols, k_group=rec["k_group"]
        )
        ref_u16 = gt[rec["source_weight"]][1]
        assert np.array_equal(dec_u16, ref_u16), f"BF16 0-ULP mismatch {rec['prefix']}"

    # 7. 100% byte-identical verification across ALL control-plane passthrough tensors!
    passthrough_names = {r["name"] for r in manifest["passthrough_entries"]}
    assert {
        "layers.0.hc_attn_fn",
        "layers.0.hc_attn_base",
        "layers.0.hc_attn_scale",
        "layers.0.attn.attn_sink",
        "layers.0.ffn.gate.weight",
        "layers.0.ffn.gate.bias",
        "layers.0.ffn.gate.bias_vl",
        "layers.0.attn_norm.weight",
        "layers.0.attn.compressor.wkv.weight",
        "layers.0.attn.indexer.wk.weight",
        "layers.1.engram.q_weight",
        "dspark.confidence.proj.weight",
        "vision.blocks.0.attn.wqkv.bias",
        "vision.blocks.0.norm1.weight",
        "image_start",
        "image_end",
    }.issubset(passthrough_names)
    for name in passthrough_names:
        ref_dtype, ref_arr = gt[name]
        assert out_entries[name].dtype == ref_dtype
        assert np.array_equal(out_arrays[name], ref_arr), f"Passthrough mismatch {name}"


def test_deepseek_v41_chunked_engram_streaming_zero_ulp(tmp_path: Path) -> None:
    """Verify row-chunked streaming Engram packing produces 0-ULP bit-exact isolated chunks."""
    src_dir = tmp_path / "src_chunked"
    out_dir = tmp_path / "out_chunked"
    gt = _build_synthetic_deepseek_v41_checkpoint(src_dir, seed=99)

    manifest = pack_deepseek_v41_checkpoint(
        src_dir,
        out_dir,
        engram_chunk_rows=64,  # 192 rows -> 3 independent streaming chunks
        verify_zero_ulp=True,
        device="cpu",
    )
    engram_layers = manifest["host_offload_engram_layers"]
    assert len(engram_layers) == 1
    rec = engram_layers[0]
    assert rec["chunked"] is True
    assert len(rec["chunks"]) == 3
    assert len(manifest["host_offload_engram_shards"]) == 3
    assert set(manifest["gpu_resident_shards"]).isdisjoint(
        set(manifest["host_offload_engram_shards"])
    )

    out_arrays, out_entries = _load_all_output_tensors(out_dir)
    fp8_parts: list[np.ndarray] = []
    sc_parts: list[np.ndarray] = []
    for ch in rec["chunks"]:
        dec_fp8, dec_sc = unpack_deepseek_v41_mxfp8(
            out_arrays,
            ch["prefix"],
            rows=ch["rows"],
            cols=ch["cols"],
            k_group=rec["k_group"],
        )
        assert dec_sc is not None
        assert out_entries[ch["scale_key"]].dtype == "F8_E8M0"
        fp8_parts.append(dec_fp8)
        sc_parts.append(dec_sc)

    full_fp8 = np.concatenate(fp8_parts, axis=0)
    full_sc = np.concatenate(sc_parts, axis=0)
    assert np.array_equal(full_fp8, gt["layers.1.engram.embed.weight"][1])
    assert np.array_equal(full_sc, gt["layers.1.engram.embed.scale"][1])


def test_deepseek_v41_atomic_rollback_preserves_prior_checkpoint(tmp_path: Path) -> None:
    """Failure mid-pack with resume=False must roll back cleanly without corrupting prior output."""
    src_dir = tmp_path / "src_rb"
    out_dir = tmp_path / "out_rb"
    _build_synthetic_deepseek_v41_checkpoint(src_dir, seed=11)

    first_manifest = pack_deepseek_v41_checkpoint(src_dir, out_dir, device="cpu")
    prior_manifest_bytes = (out_dir / "pack_manifest.json").read_bytes()
    prior_index_bytes = (out_dir / "model.safetensors.index.json").read_bytes()
    prior_shards = {sf: (out_dir / sf).read_bytes() for sf in first_manifest["weights_files"]}

    seen = 0

    def _boom(_unit: DeepSeekV41WorkUnit) -> None:
        nonlocal seen
        seen += 1
        if seen == 5:
            raise RuntimeError("simulated mid-pack I/O fault")

    with pytest.raises(RuntimeError, match="simulated mid-pack I/O fault"):
        pack_deepseek_v41_checkpoint(
            src_dir,
            out_dir,
            device="cpu",
            resume=False,
            unit_hook=_boom,
        )

    # Staging directory must be completely cleaned up and prior checkpoint untouched.
    assert not list(out_dir.glob(".bitloom_staging_*"))
    assert (out_dir / "pack_manifest.json").read_bytes() == prior_manifest_bytes
    assert (out_dir / "model.safetensors.index.json").read_bytes() == prior_index_bytes
    for sf, expected_bytes in prior_shards.items():
        assert (out_dir / sf).read_bytes() == expected_bytes


def test_deepseek_v41_resume_after_interruption_is_zero_ulp_exact(tmp_path: Path) -> None:
    """Interrupted resume=True skips completed shards on retry and matches fresh output 0-ULP."""
    src_dir = tmp_path / "src_resume"
    out_resumed = tmp_path / "out_resumed"
    out_fresh = tmp_path / "out_fresh"
    gt = _build_synthetic_deepseek_v41_checkpoint(src_dir, seed=77)

    # Fresh reference pack.
    fresh_manifest = pack_deepseek_v41_checkpoint(src_dir, out_fresh, device="cpu")

    # Run 1: crash after shard 1 has been committed to .bitloom_resume/ (during shard 2).
    run1_units: list[str] = []

    def _fail_in_shard2(unit: DeepSeekV41WorkUnit) -> None:
        run1_units.append(unit.unit_id)
        if (
            unit.weight_entry.shard_path.name == "model-00002-of-00003.safetensors"
            and len(run1_units) > 12
        ):
            raise RuntimeError("simulated power loss in shard 2")

    with pytest.raises(RuntimeError, match="simulated power loss in shard 2"):
        pack_deepseek_v41_checkpoint(
            src_dir,
            out_resumed,
            device="cpu",
            resume=True,
            unit_hook=_fail_in_shard2,
        )

    # Resume staging state must exist while final checkpoint files are NOT prematurely published.
    assert (out_resumed / ".bitloom_resume" / "state.json").is_file()
    assert not (out_resumed / "pack_manifest.json").exists()

    # Run 2: resume cleanly; units from shard 1 must be skipped (never re-executed).
    run2_units: list[str] = []
    resumed_manifest = pack_deepseek_v41_checkpoint(
        src_dir,
        out_resumed,
        device="cpu",
        resume=True,
        unit_hook=lambda u: run2_units.append(u.unit_id),
    )

    assert resumed_manifest["resumed_units"] > 0
    assert not (out_resumed / ".bitloom_resume").exists()
    # Shard 1 units were already checkpointed and must not be re-encoded in run 2.
    assert "bitmap_bf16::embed.weight" not in run2_units
    assert "bitmap_bf16::head.weight" not in run2_units
    assert resumed_manifest["summary"] == fresh_manifest["summary"]

    # Every tensor in resumed output unpacks 100% 0-ULP identically to ground truth.
    resumed_arrays, _ = _load_all_output_tensors(out_resumed)
    for rec in resumed_manifest["qat_mxfp4_layers"]:
        if not rec["is_3d_batched"]:
            r, c = rec["shape"]
            dw, ds = unpack_deepseek_v41_mxfp4_v2(resumed_arrays, rec["prefix"], rows=r, cols=c)
            assert np.array_equal(dw, gt[rec["source_weight"]][1].view(np.uint8))
            assert np.array_equal(ds, gt[rec["source_scale"]][1].view(np.uint8))
    for rec in resumed_manifest["bitmap_fp8_layers"]:
        r, c = rec["shape"]
        df, ds = unpack_deepseek_v41_mxfp8(
            resumed_arrays, rec["prefix"], rows=r, cols=c, k_group=rec["k_group"]
        )
        assert np.array_equal(df, gt[rec["source_weight"]][1])
        assert ds is not None and np.array_equal(ds, gt[rec["source_scale"]][1])
    for rec in resumed_manifest["bitmap_bf16_layers"]:
        r, c = rec["shape"]
        db = unpack_deepseek_v41_bf16_v2(
            resumed_arrays, rec["prefix"], rows=r, cols=c, k_group=rec["k_group"]
        )
        assert np.array_equal(db, gt[rec["source_weight"]][1])
