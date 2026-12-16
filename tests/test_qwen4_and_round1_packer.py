"""Pure-CPU unit tests for Round-1 BitLoom Gold packer features:

- Lossless 0-ULP ``all_bitmap_bf16`` mode (MTP / assistant draft heads)
- Qwen4 MoE classification (control plane, PLE Host/Optane N-gram offload, MTP 0-ULP, Reverse MoE)
- Qwen3.5-4B dense + built-in MTP 0-ULP packing
- Streaming multi-shard safetensors output (``model-00001-of-NNNNN.safetensors`` + index JSON)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from bitloom_core.bitmap import BitmapBf16BlockPack
from bitloom_core.schema import FormatPrimitive
from bitloom_packer.cli import build_parser
from bitloom_packer.encoders.bitmap_bf16 import unpack_bitmap_bf16_numpy
from bitloom_packer.encoders.moe_checkpoint import (
    _is_control_plane_tensor,
    _is_host_offload_ngram_tensor,
    _is_mtp_tensor,
    pack_gold_checkpoint,
)
from bitloom_packer.safetensors_io import (
    discover_safetensors_shards,
    float32_to_bf16_u16,
    iter_safetensors_entries,
    load_safetensor_entry,
    load_safetensor_raw_bytes,
    write_safetensors_file,
    write_sharded_safetensors,
)
from bitloom_vllm.config import BitLoomQuantConfig


def _unpack_bitmap_from_entries(
    entries: dict[str, object],
    prefix: str,
    rows: int,
    cols: int,
    k_group: int,
) -> np.ndarray:
    p = f"{prefix}."
    bo_u32 = np.frombuffer(
        load_safetensor_raw_bytes(entries[f"{p}block_escape_offsets"]), dtype="<u4"
    )
    bm_pack = BitmapBf16BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        per_row_dict=True,
        sign_mant=load_safetensor_raw_bytes(entries[f"{p}sign_mant"]),
        exp_bitmap=load_safetensor_raw_bytes(entries[f"{p}exp_bitmap"]),
        exp_dict=load_safetensor_raw_bytes(entries[f"{p}exp_dict"]),
        escape_exps=load_safetensor_raw_bytes(entries[f"{p}escape_exps"]),
        block_escape_offsets=tuple(int(x) for x in bo_u32.tolist()),
    )
    return unpack_bitmap_bf16_numpy(bm_pack)


def test_qwen4_tensor_predicates() -> None:
    """Verify Qwen4 control-plane, host-offload N-gram, and MTP predicates do not misfire."""
    # Host-offload PLE N-gram shards
    assert _is_host_offload_ngram_tensor(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    )
    assert not _is_host_offload_ngram_tensor("model.language_model.embed_tokens.weight")
    assert not _is_host_offload_ngram_tensor("model.language_model.layers.1.ple.key_proj.weight")

    # Control plane must catch routers, hyper-connections, indexer, conv1d, norms, ple adapters
    for name in (
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.0.router.proj.weight",
    ):
        assert _is_control_plane_tensor(name), f"Expected control plane: {name}"

    # Backbone projections must NOT be classified as control plane
    for name in (
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ):
        assert not _is_control_plane_tensor(name), f"Should NOT be control plane: {name}"

    # MTP draft-head detection
    assert _is_mtp_tensor("mtp.fc_embedding.weight")
    assert _is_mtp_tensor("mtp.layers.0.mlp.experts.gate_up_proj")
    assert _is_mtp_tensor("mtp.layers.0.self_attn.q_proj.weight")
    assert not _is_mtp_tensor("model.language_model.layers.0.self_attn.q_proj.weight")


def test_write_sharded_safetensors_single_and_multi_shard_roundtrip() -> None:
    """Verify single-file compatibility below threshold and multi-shard + index JSON above."""
    rng = np.random.default_rng(7)
    arrays = {
        f"layer.{i}.weight": rng.standard_normal((32, 64)).astype(np.float32) for i in range(6)
    }
    bf16_keys = set(arrays.keys())

    with tempfile.TemporaryDirectory() as tmp:
        single_dir = Path(tmp) / "single"
        files, idx_file, total_bytes, wmap = write_sharded_safetensors(
            single_dir,
            arrays,
            bf16_keys=bf16_keys,
            max_shard_bytes=1_000_000,
        )
        assert files == ["model.bitloom.safetensors"]
        assert idx_file is None
        assert total_bytes == 6 * 32 * 64 * 2
        assert len(wmap) == 6
        assert (single_dir / "model.bitloom.safetensors").is_file()
        assert not (single_dir / "model.safetensors.index.json").exists()

        multi_dir = Path(tmp) / "multi"
        files_m, idx_m, total_m, wmap_m = write_sharded_safetensors(
            multi_dir,
            arrays,
            bf16_keys=bf16_keys,
            max_shard_bytes=9_000,
        )
        assert idx_m == "model.safetensors.index.json"
        assert len(files_m) >= 3
        assert total_m == total_bytes
        index_json = json.loads((multi_dir / idx_m).read_text(encoding="utf-8"))
        assert index_json["metadata"]["total_size"] == total_bytes
        assert set(index_json["weight_map"].keys()) == set(arrays.keys())
        assert set(wmap_m.values()) == set(files_m)

        shards = discover_safetensors_shards(multi_dir)
        assert len(shards) == len(files_m)
        loaded = {e.name: load_safetensor_entry(e) for e in iter_safetensors_entries(multi_dir)}
        assert set(loaded.keys()) == set(arrays.keys())
        for name, orig in arrays.items():
            ref_u16 = float32_to_bf16_u16(orig)
            got_u16 = float32_to_bf16_u16(loaded[name])
            assert np.array_equal(got_u16, ref_u16)


def test_pack_gold_all_bitmap_bf16_assistant_zero_ulp_cpu() -> None:
    """Verify `--all-bitmap-bf16` packs an assistant MTP draft head with strict 0-ULP fidelity."""
    rng = np.random.default_rng(101)
    h, inter, vocab = 128, 256, 64

    raw_arrays: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, h)) * 0.03).astype(np.float32),
        "pre_projection.weight": (rng.standard_normal((h, h * 2)) * 0.04).astype(np.float32),
        "post_projection.weight": (rng.standard_normal((h * 2, h)) * 0.04).astype(np.float32),
        "model.layers.0.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.self_attn.o_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.mlp.gate_proj.weight": (rng.standard_normal((inter, h)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.mlp.up_proj.weight": (rng.standard_normal((inter, h)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((h, inter)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.input_layernorm.weight": np.ones((h,), dtype=np.float32) * 1.05,
        "model.layers.0.layer_scalar": np.array([1.25], dtype=np.float32),
        "model.norm.weight": np.ones((h,), dtype=np.float32) * 0.95,
    }

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "assistant_src"
        out_dir = Path(tmp) / "assistant_gold"
        src_dir.mkdir(parents=True)
        write_safetensors_file(
            src_dir / "model.safetensors",
            raw_arrays,
            bf16_keys=set(raw_arrays.keys()),
        )
        (src_dir / "config.json").write_text(
            json.dumps({"architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4"}),
            encoding="utf-8",
        )
        (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

        parser = build_parser()
        parsed = parser.parse_args(
            [
                "pack-gold",
                str(src_dir),
                "--output-dir",
                str(out_dir),
                "--all-bitmap-bf16",
                "--k-group",
                "128",
            ]
        )
        assert parsed.all_bitmap_bf16 is True

        manifest = pack_gold_checkpoint(
            src_dir,
            out_dir,
            all_bitmap_bf16=True,
            k_group=128,
            device="cpu",
        )
        assert manifest["all_bitmap_bf16"] is True
        assert manifest["recipe"] == "bitloom_gold_bitmap_bf16"
        assert manifest["weights_file"] == "model.bitloom.safetensors"
        assert manifest["weights_index_file"] is None
        s = manifest["summary"]
        assert s["packed_moe_layers"] == 0
        assert s["packed_dense_layers"] == 0
        assert s["packed_bitmap_embed_layers"] == 1
        assert s["packed_bitmap_linear_layers"] == 7
        assert s["host_offload_ngram_bytes"] == 0
        assert s["gpu_resident_bytes"] == s["total_checkpoint_tensor_bytes"]
        assert (out_dir / "tokenizer_config.json").is_file()

        entries = {e.name: e for e in iter_safetensors_entries(out_dir)}
        # Every single 2D layer must reconstruct with exact 0-ULP identity
        for rec in [*manifest["bitmap_embed_layers"], *manifest["bitmap_linear_layers"]]:
            tname = rec["tensor"]
            rows, cols = rec["shape"]
            got_u16 = _unpack_bitmap_from_entries(entries, rec["prefix"], rows, cols, 128)
            ref_u16 = float32_to_bf16_u16(raw_arrays[tname])
            assert np.array_equal(got_u16, ref_u16), f"Non-zero ULP error on {tname}"

        # 1D control-plane tensors untouched
        for norm_key in (
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.layer_scalar",
            "model.norm.weight",
        ):
            got = float32_to_bf16_u16(load_safetensor_entry(entries[norm_key]))
            ref = float32_to_bf16_u16(raw_arrays[norm_key])
            assert np.array_equal(got, ref)

        qcfg = BitLoomQuantConfig.from_config_file(out_dir / "bitloom_config.json")
        assert qcfg.online_packing is False
        assert qcfg.bitloom_config.default_layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
        assert qcfg.bitloom_config.default_layer_spec.logical_bits == 16


def test_pack_gold_qwen4_classification_host_offload_mtp_and_sharding_cpu() -> None:
    """Verify Qwen4 full classification, PLE N-gram offload separation, MTP 0-ULP, and sharding."""
    rng = np.random.default_rng(404)
    h, inter_moe, inter_shared, num_e, vocab = 128, 32, 64, 6, 48
    lp = "model.language_model.layers.0"

    w2_experts = (rng.standard_normal((num_e, h, inter_moe)) * 0.05).astype(np.float32)
    w2_experts[2, 0, 0] = 9.0
    w2_experts[5, 1, 1] = -8.7
    w13_experts = (rng.standard_normal((num_e, 2 * inter_moe, h)) * 0.05).astype(np.float32)

    mtp_w2 = (rng.standard_normal((num_e, h, inter_moe)) * 0.04).astype(np.float32)
    mtp_w13 = (rng.standard_normal((num_e, 2 * inter_moe, h)) * 0.04).astype(np.float32)

    raw_arrays: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((vocab, h)) * 0.03).astype(
            np.float32
        ),
        "lm_head.weight": (rng.standard_normal((vocab, h)) * 0.03).astype(np.float32),
        # Backbone MoE + shared expert + linear_attn + self_attn
        f"{lp}.mlp.experts.gate_up_proj": w13_experts,
        f"{lp}.mlp.experts.down_proj": w2_experts,
        f"{lp}.mlp.gate.weight": (rng.standard_normal((num_e, h)) * 0.02).astype(np.float32),
        f"{lp}.mlp.shared_expert_gate.weight": (rng.standard_normal((1, h)) * 0.02).astype(
            np.float32
        ),
        f"{lp}.mlp.shared_expert.gate_proj.weight": (
            rng.standard_normal((inter_shared, h)) * 0.04
        ).astype(np.float32),
        f"{lp}.mlp.shared_expert.up_proj.weight": (
            rng.standard_normal((inter_shared, h)) * 0.04
        ).astype(np.float32),
        f"{lp}.mlp.shared_expert.down_proj.weight": (
            rng.standard_normal((h, inter_shared)) * 0.04
        ).astype(np.float32),
        f"{lp}.linear_attn.in_proj_qkv.weight": (rng.standard_normal((h, h)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.linear_attn.out_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.linear_attn.conv1d.weight": (rng.standard_normal((h, 1, 4)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.linear_attn.A_log": np.ones((16,), dtype=np.float32),
        f"{lp}.linear_attn.dt_bias": np.zeros((16,), dtype=np.float32),
        f"{lp}.linear_attn.norm.weight": np.ones((32,), dtype=np.float32),
        # Control plane: hyper_connection & indexer & ple adapter
        f"{lp}.attn_hyper_connection.input_mix_weight_down.weight": (
            rng.standard_normal((32, h)) * 0.02
        ).astype(np.float32),
        f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight": (
            rng.standard_normal((h, 32)) * 0.02
        ).astype(np.float32),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (
            rng.standard_normal((32, h)) * 0.02
        ).astype(np.float32),
        f"{lp}.self_attn.indexer.index_qk_proj.weight": (
            rng.standard_normal((32, h)) * 0.03
        ).astype(np.float32),
        "model.language_model.layers.1.ple.key_proj.weight": (
            rng.standard_normal((32, h)) * 0.03
        ).astype(np.float32),
        # Host/Optane PLE N-gram huge table shards
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
            rng.standard_normal((256, 32)) * 0.02
        ).astype(np.float32),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": (
            rng.standard_normal((256, 32)) * 0.02
        ).astype(np.float32),
        # Built-in MTP draft head (2D linear + 3D experts + control plane)
        "mtp.fc_embedding.weight": (rng.standard_normal((h, h)) * 0.03).astype(np.float32),
        "mtp.fc_hidden.weight": (rng.standard_normal((h, h)) * 0.03).astype(np.float32),
        "mtp.layers.0.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.03).astype(
            np.float32
        ),
        "mtp.layers.0.mlp.experts.gate_up_proj": mtp_w13,
        "mtp.layers.0.mlp.experts.down_proj": mtp_w2,
        "mtp.layers.0.mlp.gate.weight": (rng.standard_normal((num_e, h)) * 0.02).astype(np.float32),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (
            rng.standard_normal((32, h)) * 0.02
        ).astype(np.float32),
        # Vision tower
        "model.visual.blocks.0.attn.qkv.weight": (rng.standard_normal((64, 64)) * 0.03).astype(
            np.float32
        ),
    }

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "qwen4_src"
        out_dir = Path(tmp) / "qwen4_gold"
        src_dir.mkdir(parents=True)
        (src_dir / "tokenizer-compat").mkdir(parents=True)
        (src_dir / "tokenizer-compat" / "tokenizer_config.json").write_text(
            '{"compat": true}\n', encoding="utf-8"
        )
        (src_dir / "encoding_qwen4.py").write_text("# stub\n", encoding="utf-8")
        write_safetensors_file(
            src_dir / "model.safetensors",
            raw_arrays,
            bf16_keys=set(raw_arrays.keys()),
        )
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "model_type": "qwen4_moe",
                    "tie_word_embeddings": False,
                }
            ),
            encoding="utf-8",
        )

        # Force multi-shard output (~80 KB max shard size)
        manifest = pack_gold_checkpoint(
            src_dir,
            out_dir,
            logical_bits=7,
            escape_value_bits=6,
            escape_target=0.18,
            k_group=128,
            max_super_experts=2,
            pack_embed_bitmap=True,
            max_shard_size_gb=0.00008,
            device="cpu",
        )

        assert manifest["weights_index_file"] == "model.safetensors.index.json"
        assert len(manifest["weights_files"]) >= 3
        assert (out_dir / "model.safetensors.index.json").is_file()
        assert (out_dir / "tokenizer-compat" / "tokenizer_config.json").is_file()
        assert (out_dir / "encoding_qwen4.py").is_file()

        s = manifest["summary"]
        # Only backbone layer 0 MoE is lossy-packed; mtp.layers.0.mlp.experts is NOT touched!
        assert s["packed_moe_layers"] == 1
        assert manifest["moe_layers"][0]["prefix"] == f"{lp}.mlp.experts"
        assert manifest["moe_layers"][0]["super_expert_ids"] == [2, 5]
        # Dense backbone: shared_expert (3) + linear_attn (2) = 5
        assert s["packed_dense_layers"] == 5
        # Embed + lm_head = 2
        assert s["packed_bitmap_embed_layers"] == 2
        # MTP 2D linear layers: fc_embedding, fc_hidden, self_attn.q_proj = 3
        assert s["packed_bitmap_linear_layers"] == 3
        # Host offload N-gram: 2 shards x 256*32*2 bytes = 32768 bytes
        assert s["host_offload_ngram_tensors"] == 2
        assert s["host_offload_ngram_bytes"] == 2 * 256 * 32 * 2
        assert (
            s["gpu_resident_bytes"] + s["host_offload_ngram_bytes"]
            == (s["total_checkpoint_tensor_bytes"])
        )
        assert s["gpu_resident_bytes"] > 0

        # Host offload shards must be cleanly separated from GPU-resident shards
        ngram_shards = set(manifest["host_offload_ngram_shards"])
        assert len(ngram_shards) >= 1
        index_data = json.loads((out_dir / "model.safetensors.index.json").read_text("utf-8"))
        wmap = index_data["weight_map"]
        for tname, shard_name in wmap.items():
            if shard_name in ngram_shards:
                assert "ngram_embedding" in tname, (
                    f"GPU-resident tensor {tname!r} mixed into host-offload shard {shard_name!r}"
                )

        # Read back every tensor via discover_safetensors_shards / iter_safetensors_entries
        entries = {e.name: e for e in iter_safetensors_entries(out_dir)}
        # Control plane + host offload + 3D MTP experts remain raw BF16
        for raw_key in (
            f"{lp}.mlp.gate.weight",
            f"{lp}.mlp.shared_expert_gate.weight",
            f"{lp}.attn_hyper_connection.input_mix_weight_down.weight",
            f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            f"{lp}.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj",
            "mtp.layers.0.mlp.gate.weight",
            "model.visual.blocks.0.attn.qkv.weight",
        ):
            assert raw_key in entries, f"Missing passthrough tensor: {raw_key}"
            assert entries[raw_key].dtype == "BF16"

        # Verify 0-ULP identity on embed, lm_head, and all MTP 2D bitmap_bf16 layers
        for rec in [*manifest["bitmap_embed_layers"], *manifest["bitmap_linear_layers"]]:
            tname = rec["tensor"]
            rows, cols = rec["shape"]
            got_u16 = _unpack_bitmap_from_entries(entries, rec["prefix"], rows, cols, 128)
            ref_u16 = float32_to_bf16_u16(raw_arrays[tname])
            assert np.array_equal(got_u16, ref_u16), f"Non-zero ULP error on {tname}"

        # Verify BitLoomQuantConfig skip rules do NOT accidentally skip shared_expert.gate_proj!
        qcfg = BitLoomQuantConfig.from_config_file(out_dir / "bitloom_config.json")
        assert qcfg.should_skip_layer(f"{lp}.mlp.gate") is True
        assert qcfg.should_skip_layer(f"{lp}.mlp.shared_expert_gate") is True
        assert qcfg.should_skip_layer(f"{lp}.mlp.shared_expert.gate_proj") is False
        assert qcfg.should_skip_layer(f"{lp}.attn_hyper_connection.input_mix_weight_down") is True
        assert qcfg.should_skip_layer(f"{lp}.self_attn.indexer.index_qk_proj") is True
        assert qcfg.should_skip_layer("mtp.layers.0.mlp.experts") is True
        assert qcfg.should_skip_layer("mtp.fc_embedding") is False
        mtp_spec, mtp_ov = qcfg._resolve_spec_for_prefix("mtp.fc_embedding")
        assert mtp_ov is True
        assert mtp_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8 and mtp_spec.logical_bits == 16


def test_pack_gold_qwen35_dense_with_builtin_mtp_zero_ulp_cpu() -> None:
    """Verify Qwen3.5-4B dense backbone + built-in MTP 0-ULP bitmap_bf16 single-file export."""
    rng = np.random.default_rng(354)
    h, inter, vocab = 128, 256, 48
    lp = "model.language_model.layers.0"

    raw_arrays: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((vocab, h)) * 0.03).astype(
            np.float32
        ),
        f"{lp}.input_layernorm.weight": np.ones((h,), dtype=np.float32) * 1.1,
        f"{lp}.post_attention_layernorm.weight": np.ones((h,), dtype=np.float32) * 0.9,
        f"{lp}.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(np.float32),
        f"{lp}.self_attn.o_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(np.float32),
        f"{lp}.mlp.gate_proj.weight": (rng.standard_normal((inter, h)) * 0.04).astype(np.float32),
        f"{lp}.mlp.up_proj.weight": (rng.standard_normal((inter, h)) * 0.04).astype(np.float32),
        f"{lp}.mlp.down_proj.weight": (rng.standard_normal((h, inter)) * 0.04).astype(np.float32),
        "mtp.fc.weight": (rng.standard_normal((h, h * 2)) * 0.04).astype(np.float32),
        "mtp.layers.0.input_layernorm.weight": np.ones((h,), dtype=np.float32) * 1.07,
        "mtp.layers.0.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(
            np.float32
        ),
        "mtp.layers.0.mlp.down_proj.weight": (rng.standard_normal((h, inter)) * 0.04).astype(
            np.float32
        ),
        "model.visual.blocks.0.attn.qkv.weight": (rng.standard_normal((64, 64)) * 0.04).astype(
            np.float32
        ),
    }

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "qwen35_src"
        out_dir = Path(tmp) / "qwen35_gold"
        src_dir.mkdir(parents=True)
        write_safetensors_file(
            src_dir / "model.safetensors",
            raw_arrays,
            bf16_keys=set(raw_arrays.keys()),
        )
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "tie_word_embeddings": True,
                }
            ),
            encoding="utf-8",
        )

        manifest = pack_gold_checkpoint(
            src_dir,
            out_dir,
            logical_bits=7,
            escape_value_bits=6,
            escape_target=0.18,
            k_group=128,
            pack_embed_bitmap=True,
            device="cpu",
        )
        assert manifest["weights_file"] == "model.bitloom.safetensors"
        assert manifest["weights_index_file"] is None
        s = manifest["summary"]
        assert s["packed_moe_layers"] == 0
        assert s["packed_dense_layers"] == 5
        assert s["packed_bitmap_embed_layers"] == 1
        assert s["packed_bitmap_linear_layers"] == 3
        assert s["host_offload_ngram_bytes"] == 0

        entries = {e.name: e for e in iter_safetensors_entries(out_dir)}
        # MTP layernorm must NOT be modified by SINQ absorption
        mtp_norm_after = float32_to_bf16_u16(
            load_safetensor_entry(entries["mtp.layers.0.input_layernorm.weight"])
        )
        mtp_norm_before = float32_to_bf16_u16(raw_arrays["mtp.layers.0.input_layernorm.weight"])
        assert np.array_equal(mtp_norm_after, mtp_norm_before)

        # All MTP 2D linear layers and embed_tokens are 0-ULP bitmap_bf16
        for rec in [*manifest["bitmap_embed_layers"], *manifest["bitmap_linear_layers"]]:
            rows, cols = rec["shape"]
            got_u16 = _unpack_bitmap_from_entries(entries, rec["prefix"], rows, cols, 128)
            ref_u16 = float32_to_bf16_u16(raw_arrays[rec["tensor"]])
            assert np.array_equal(got_u16, ref_u16)


def test_sensenova_loop_and_dflash2_control_plane_passthrough_gold_and_diamond() -> None:
    """Verify mhc_attn/mhc_ffn/loop_gate/candidate_selector passthrough in Gold & Diamond."""
    from bitloom_packer.encoders.lut5_sel_ckpt import pack_gold_lut5_sel_checkpoint

    for name in (
        "model.language_model.layers.4.mhc_attn.weight",
        "model.language_model.layers.4.mhc_attn.bias",
        "model.language_model.layers.4.mhc_ffn.weight",
        "model.language_model.layers.4.mhc_ffn.bias",
        "model.loop_gate.logits",
        "model.language_model.loop_gate.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "candidate_selector.hidden_projection.weight",
    ):
        assert _is_control_plane_tensor(name), f"Expected control plane: {name}"

    rng = np.random.default_rng(64832)
    h = 128

    # 1. SenseNova-Loop-9B style checkpoint under Gold (lut5_sel)
    loop_arrays: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((32, h)) * 0.03).astype(
            np.float32
        ),
        "lm_head.weight": (rng.standard_normal((32, h)) * 0.03).astype(np.float32),
        "model.language_model.layers.4.self_attn.q_proj.weight": (
            rng.standard_normal((h, h)) * 0.04
        ).astype(np.float32),
        # Use 24 rows (>= min_dim=16, e.g. streams=4) to ensure control-plane guard catches it,
        # not merely the small-dimension fallback.
        "model.language_model.layers.4.mhc_attn.weight": (
            rng.standard_normal((24, h * 2)) * 0.02
        ).astype(np.float32),
        "model.language_model.layers.4.mhc_ffn.weight": (
            rng.standard_normal((24, h * 2)) * 0.02
        ).astype(np.float32),
        "model.language_model.loop_gate.weight": (rng.standard_normal((24, h)) * 0.02).astype(
            np.float32
        ),
    }

    # 2. SenseNova-Loop-9B-DFlash2 style checkpoint under Diamond (--all-bitmap-bf16)
    dflash_arrays: dict[str, np.ndarray] = {
        "fc.weight": (rng.standard_normal((h, h * 5)) * 0.03).astype(np.float32),
        "layers.0.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(np.float32),
        "candidate_selector.predecessor_codebook": (rng.standard_normal((64, 32)) * 0.02).astype(
            np.float32
        ),
        "candidate_selector.successor_codebook": (rng.standard_normal((64, 32)) * 0.02).astype(
            np.float32
        ),
        "candidate_selector.hidden_projection.weight": (rng.standard_normal((32, h)) * 0.02).astype(
            np.float32
        ),
    }

    with tempfile.TemporaryDirectory() as tmp:
        loop_src = Path(tmp) / "loop_src"
        loop_out = Path(tmp) / "loop_gold"
        loop_src.mkdir()
        write_safetensors_file(
            loop_src / "model.safetensors",
            loop_arrays,
            bf16_keys={
                "model.language_model.embed_tokens.weight",
                "lm_head.weight",
                "model.language_model.layers.4.self_attn.q_proj.weight",
            },
        )
        (loop_src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["SenseNovaLoopForConditionalGeneration"],
                    "model_type": "sensenova_loop",
                }
            ),
            encoding="utf-8",
        )

        loop_manifest = pack_gold_lut5_sel_checkpoint(
            loop_src,
            loop_out,
            dense_group_size=32,
            all_bitmap_bf16=False,
            pack_embed_bitmap=True,
            device="cpu",
        )
        loop_entries = {e.name: e for e in iter_safetensors_entries(loop_out)}
        for key in (
            "model.language_model.layers.4.mhc_attn.weight",
            "model.language_model.layers.4.mhc_ffn.weight",
            "model.language_model.loop_gate.weight",
        ):
            assert key in loop_entries, f"Expected verbatim passthrough in Gold: {key}"
            assert loop_entries[key].dtype == "F32"
        assert loop_manifest["summary"]["packed_dense_layers"] == 1
        loop_qcfg = BitLoomQuantConfig.from_config_file(loop_out / "bitloom_config.json")
        assert loop_qcfg.should_skip_layer("model.layers.4.mhc_attn") is True
        assert loop_qcfg.should_skip_layer("model.layers.4.mhc_ffn") is True
        assert loop_qcfg.should_skip_layer("model.loop_gate") is True
        assert loop_qcfg.should_skip_layer("model.layers.4.self_attn.q_proj") is False

        dflash_src = Path(tmp) / "dflash_src"
        dflash_out = Path(tmp) / "dflash_diamond"
        dflash_src.mkdir()
        write_safetensors_file(
            dflash_src / "model.safetensors",
            dflash_arrays,
            bf16_keys=set(dflash_arrays.keys()),
        )
        (dflash_src / "config.json").write_text(
            json.dumps({"architectures": ["DFlash2DraftModel"], "model_type": "qwen3"}),
            encoding="utf-8",
        )

        dflash_manifest = pack_gold_lut5_sel_checkpoint(
            dflash_src,
            dflash_out,
            all_bitmap_bf16=True,
            device="cpu",
        )
        dflash_entries = {e.name: e for e in iter_safetensors_entries(dflash_out)}
        for key in (
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
            "candidate_selector.hidden_projection.weight",
        ):
            assert key in dflash_entries, f"Expected verbatim passthrough in Diamond: {key}"
            assert dflash_entries[key].dtype == "BF16"
        assert dflash_manifest["summary"]["packed_bitmap_linear_layers"] == 2
        dflash_qcfg = BitLoomQuantConfig.from_config_file(dflash_out / "bitloom_config.json")
        assert dflash_qcfg.should_skip_layer("candidate_selector.hidden_projection") is True
        assert dflash_qcfg.should_skip_layer("fc") is False
