"""Unit tests for Diamond FP8 Host PLE quantization and incremental checkpoint upgrade (W161)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from bitloom_packer.cli import main as cli_main
from bitloom_packer.encoders.lut5_sel_ckpt import pack_gold_lut5_sel_checkpoint
from bitloom_packer.encoders.ple_fp8 import (
    FP8_E4M3_MAX,
    PLE_EMBEDDING_DTYPE_CONFIG_VALUE,
    apply_ple_fp8_hf_config,
    dequantize_ple_fp8_numpy,
    is_ple_ngram_shard_tensor,
    normalize_ple_dtype,
    ple_weight_scale_name,
    quantize_ple_shard_fp8_numpy,
    split_ple_ngram_shard_name,
    upgrade_checkpoint_ple_to_fp8,
)
from bitloom_packer.safetensors_io import (
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    write_safetensors_file,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_qwen4_ple_source(src_dir: Path) -> dict[str, np.ndarray]:
    """Create a tiny synthetic Qwen4-like BF16 checkpoint with 2D dense + 4 PLE shards."""
    rng = np.random.default_rng(20261217)
    src_dir.mkdir(parents=True, exist_ok=True)

    # Minimal VLM-style config.json matching Qwen4-35B-A3B layout.
    hf_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 64,
            "ple_embed_dim": 32,
            "ple_layer_ids": [2],
        },
    }
    (src_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text(
        '{"model_max_length": 131072}\n', encoding="utf-8"
    )

    # GPU tensors (1 dense linear + 1 norm) + 4 PLE shards with slightly different scales.
    tensors: dict[str, np.ndarray] = {
        "model.language_model.layers.0.self_attn.q_proj.weight": rng.normal(
            0.0, 0.05, size=(64, 64)
        ).astype(np.float32),
        "model.language_model.layers.0.input_layernorm.weight": np.ones((64,), dtype=np.float32),
    }
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    for shard_id in range(4):
        scale = 0.04 * (1.0 + 0.15 * shard_id)
        tensors[f"{ple_prefix}.shard_{shard_id}.weight"] = rng.normal(
            0.0, scale, size=(512, 32)
        ).astype(np.float32)

    write_safetensors_file(
        src_dir / "model.safetensors",
        tensors,
        bf16_keys=set(tensors.keys()),
    )
    return tensors


def test_ple_fp8_quantize_dequantize_sqnr_and_zero_guard() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.08, size=(1024, 128)).astype(np.float32)
    max_abs = float(np.max(np.abs(x)))
    weight_scale = float(np.float32(max_abs / FP8_E4M3_MAX))

    q_u8, sig_pow, noise_pow, max_err = quantize_ple_shard_fp8_numpy(x, weight_scale)
    assert q_u8.dtype == np.uint8
    assert q_u8.shape == x.shape

    sqnr_db = 10.0 * math.log10(sig_pow / noise_pow)
    assert sqnr_db > 30.0, f"Expected FP8 E4M3 PLE SQNR > 30 dB, got {sqnr_db:.2f} dB"

    # Dequantize formula must match vLLM Qwen4ExpPLEFp8EmbeddingMethod.dequantize:
    # embeddings.to(output_dtype) * weight_scale.to(output_dtype)
    recon = dequantize_ple_fp8_numpy(q_u8, weight_scale)
    assert recon.dtype == np.float32
    assert recon.shape == x.shape
    assert np.isclose(float(np.max(np.abs(x - recon))), max_err, atol=1e-7)

    # Zero-tensor guard: weight_scale=0.0 or all-zero input must not produce NaN/Inf.
    zeros = np.zeros((32, 16), dtype=np.float32)
    q_z, sig_z, noise_z, err_z = quantize_ple_shard_fp8_numpy(zeros, 0.0)
    assert np.all(q_z == 0)
    assert sig_z == 0.0 and noise_z == 0.0 and err_z == 0.0

    # Optional cross-check against torch.float8_e4m3fn when torch is installed.
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        torch = None
    if torch is not None:
        t = torch.from_numpy(x)
        t_scale = torch.tensor([weight_scale], dtype=torch.float32)
        t_q = torch.clamp(t / t_scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        assert np.array_equal(q_u8, t_q.view(torch.uint8).numpy())
        t_recon = t_q.to(torch.float32) * t_scale
        assert np.allclose(recon, t_recon.numpy(), atol=0.0, rtol=0.0)


def test_ple_fp8_helpers_and_hf_config_mutation() -> None:
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"
    assert is_ple_ngram_shard_tensor(name)
    assert split_ple_ngram_shard_name(name) == (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        127,
    )
    assert (
        ple_weight_scale_name("model.language_model.layers.1.ple.ple_embedding.ngram_embedding")
        == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    )
    assert not is_ple_ngram_shard_tensor("model.language_model.layers.1.ple.key_proj.weight")

    assert normalize_ple_dtype("fp8") == "fp8"
    assert normalize_ple_dtype("float8_e4m3fn") == "fp8"
    assert normalize_ple_dtype("bf16") == "bf16"
    with pytest.raises(ValueError, match="unsupported ple_dtype"):
        normalize_ple_dtype("int4")

    # VLM config updates text_config without mutating the original dict.
    vlm_cfg = {"model_type": "qwen4_moe", "text_config": {"hidden_size": 64}}
    out_vlm = apply_ple_fp8_hf_config(vlm_cfg)
    assert "ple_embedding_dtype" not in vlm_cfg["text_config"]
    assert out_vlm["text_config"]["ple_embedding_dtype"] == PLE_EMBEDDING_DTYPE_CONFIG_VALUE

    # Non-VLM config updates top-level key.
    plain_cfg = {"model_type": "qwen4_exp"}
    out_plain = apply_ple_fp8_hf_config(plain_cfg)
    assert out_plain["ple_embedding_dtype"] == PLE_EMBEDDING_DTYPE_CONFIG_VALUE


def test_pack_gold_lut5_sel_ple_fp8_and_bf16_fallback(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    _make_synthetic_qwen4_ple_source(src_dir)

    # 1) Default ple_dtype="fp8"
    out_fp8 = tmp_path / "out_fp8"
    manifest_fp8 = pack_gold_lut5_sel_checkpoint(
        src_dir,
        out_fp8,
        max_shard_size_gb=0.00004,
        device="cpu",
    )
    cfg_fp8 = json.loads((out_fp8 / "config.json").read_text(encoding="utf-8"))
    assert cfg_fp8["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"
    assert manifest_fp8["ple_fp8"]["num_shards"] == 4
    assert manifest_fp8["ple_fp8"]["weighted_sqnr_db"] > 30.0
    assert manifest_fp8["summary"]["ple_embedding_dtype"] == "float8_e4m3fn"

    # Expected bytes: 4 * 512 * 32 * 1 (FP8) + 4 (F32 weight_scale) = 65540 bytes
    assert manifest_fp8["summary"]["host_offload_ngram_bytes"] == 4 * 512 * 32 + 4
    assert manifest_fp8["summary"]["host_offload_ngram_tensors"] == 5

    idx_fp8 = json.loads((out_fp8 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    scale_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    assert scale_key in idx_fp8["weight_map"]

    entries = {e.name: e for e in iter_safetensors_entries(out_fp8)}
    assert entries[scale_key].dtype == "F32"
    assert entries[scale_key].shape == (1,)
    scale_val = float(np.frombuffer(load_safetensor_raw_bytes(entries[scale_key]), dtype="<f4")[0])
    assert scale_val > 0.0

    for sid in range(4):
        k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
        assert k in idx_fp8["weight_map"]
        assert entries[k].dtype == "F8_E4M3"
        assert entries[k].shape == (512, 32)

    # 2) Explicit ple_dtype="bf16" fallback preserves raw BF16 PLE and skips ple_embedding_dtype
    out_bf16 = tmp_path / "out_bf16"
    manifest_bf16 = pack_gold_lut5_sel_checkpoint(
        src_dir,
        out_bf16,
        max_shard_size_gb=0.00004,
        device="cpu",
        ple_dtype="bf16",
    )
    cfg_bf16 = json.loads((out_bf16 / "config.json").read_text(encoding="utf-8"))
    assert "ple_embedding_dtype" not in cfg_bf16["text_config"]
    assert "ple_fp8" not in manifest_bf16
    assert manifest_bf16["summary"]["host_offload_ngram_bytes"] == 4 * 512 * 32 * 2
    entries_bf16 = {e.name: e for e in iter_safetensors_entries(out_bf16)}
    assert (
        entries_bf16[
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        ].dtype
        == "BF16"
    )

    # 3) Incremental upgrade of the BF16-PLE packed checkpoint must reuse GPU shards byte-for-byte!
    out_upgraded = tmp_path / "out_upgraded"
    rc = cli_main(
        [
            "upgrade-ple-fp8",
            str(out_bf16),
            "--output-dir",
            str(out_upgraded),
            "--max-shard-size-gb",
            "0.00004",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    # Verify pure-GPU shards have 100% identical SHA-256 bytes!
    bf16_idx = json.loads((out_bf16 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    bf16_ngram_shards = set(manifest_bf16["host_offload_ngram_shards"])
    bf16_gpu_shards = sorted(set(bf16_idx["weight_map"].values()) - bf16_ngram_shards)
    assert len(bf16_gpu_shards) >= 1

    upg_idx = json.loads(
        (out_upgraded / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    upg_manifest = json.loads((out_upgraded / "pack_manifest.json").read_text(encoding="utf-8"))
    upg_cfg = json.loads((out_upgraded / "config.json").read_text(encoding="utf-8"))

    assert upg_cfg["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"
    assert scale_key in upg_idx["weight_map"]
    assert upg_manifest["ple_fp8"]["weighted_sqnr_db"] > 30.0
    assert upg_manifest["summary"]["host_offload_ngram_bytes"] == 4 * 512 * 32 + 4

    for i, src_gpu_shard in enumerate(bf16_gpu_shards, start=1):
        dst_gpu_shard = upg_manifest["weights_files"][i - 1]
        assert _sha256_file(out_bf16 / src_gpu_shard) == _sha256_file(
            out_upgraded / dst_gpu_shard
        ), f"GPU shard {src_gpu_shard} -> {dst_gpu_shard} SHA-256 mismatch!"

    # Also verify direct API call raises cleanly on missing PLE tensors.
    empty_dir = tmp_path / "no_ple"
    empty_dir.mkdir()
    write_safetensors_file(
        empty_dir / "model.safetensors", {"a.weight": np.zeros((4, 4), np.float32)}
    )
    with pytest.raises(ValueError, match="No PLE N-gram shard tensors"):
        upgrade_checkpoint_ple_to_fp8(empty_dir, tmp_path / "no_ple_out", device="cpu")
