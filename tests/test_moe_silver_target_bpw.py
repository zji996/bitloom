"""CPU unit tests for floor-aware 3D MoE `--target-bpw` packing and Full-Attention protection."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from bitloom_core.schema import FORMAT_VERSION, FORMAT_VERSION_V2, SuperExpertPolicy
from bitloom_packer.encoders._moe_ckpt_gold import (
    DEFAULT_MOE_SHARED_MLP_MIN_BPW,
    _is_protected_moe_shared_mlp_tensor,
)
from bitloom_packer.encoders._rd_curves import _v2_target_escape_bytes_from_bpw
from bitloom_packer.encoders.moe_checkpoint import (
    export_packed_moe_layer,
    pack_gold_checkpoint,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_FULL_ATTN_MIN_BPW,
    allocate_escape_v2_nonlinear_numpy,
    solve_moe_pair_target_bpw,
    v2_zero_escape_floor_bpw,
)
from bitloom_packer.safetensors_io import (
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    write_safetensors_file,
)


def _make_llm_weight(seed: int, shape: tuple[int, ...], scale: float = 0.02) -> np.ndarray:
    """Generate realistic LLM weights (near-Gaussian with lognormal channel imbalance)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, scale, size=shape)
    if len(shape) == 2:
        row_mult = rng.lognormal(0.0, 0.25, size=(shape[0], 1))
        col_mult = rng.lognormal(0.0, 0.25, size=(1, shape[1]))
        return (base * row_mult * col_mult).astype(np.float32)
    if len(shape) == 3:
        row_mult = rng.lognormal(0.0, 0.25, size=(shape[0], shape[1], 1))
        col_mult = rng.lognormal(0.0, 0.25, size=(shape[0], 1, shape[2]))
        return (base * row_mult * col_mult).astype(np.float32)
    return base.astype(np.float32)


def test_v2_zero_escape_floor_and_pair_budget_solver_gemma_and_qwen4() -> None:
    """Verify exact K=704 floor (~4.4794 bpw) and floor-aware (W13, W2) budget conservation."""
    # Gemma 4 26B shape: H=2816, I=704, k_group=256.
    gemma_w2_floor = v2_zero_escape_floor_bpw(2816, 704, 256)
    gemma_w13_floor = v2_zero_escape_floor_bpw(1408, 2816, 256)
    assert math.isclose(gemma_w2_floor, 4.4794, abs_tol=2e-4)
    assert gemma_w13_floor < 4.08
    # Confirm naive 4.40 bpw collapses Gemma W2 escape byte budget to 0.
    assert _v2_target_escape_bytes_from_bpw(2816, 704, 256, 4.40) == 0

    g_w13, g_w2 = solve_moe_pair_target_bpw(2816, 704, 4.40, k_group=256)
    assert g_w2 >= 4.60 > gemma_w2_floor
    assert _v2_target_escape_bytes_from_bpw(2816, 704, 256, g_w2) > 0
    assert math.isclose(g_w13, 4.30, abs_tol=1e-6)
    assert math.isclose((2.0 * g_w13 + g_w2) / 3.0, 4.40, abs_tol=1e-6)

    # Qwen4 35B shape: H=2048, I=512, k_group=256.
    q_w13, q_w2 = solve_moe_pair_target_bpw(2048, 512, 4.40, k_group=256)
    assert q_w2 >= 4.60 > 4.4794
    assert math.isclose(q_w13, 4.30, abs_tol=1e-6)
    assert math.isclose((2.0 * q_w13 + q_w2) / 3.0, 4.40, abs_tol=1e-6)

    # Aggressive target_bpw=4.25 clamps W13 safely above its own floor + headroom.
    tight_w13, tight_w2 = solve_moe_pair_target_bpw(2816, 704, 4.25, k_group=256)
    assert tight_w2 >= 4.60
    assert tight_w13 >= gemma_w13_floor + 0.12 - 1e-9
    assert _v2_target_escape_bytes_from_bpw(1408, 2816, 256, tight_w13) > 0

    # High target_bpw=4.80 (above both floors + headroom) assigns uniform 4.80 without skew.
    hi_w13, hi_w2 = solve_moe_pair_target_bpw(2816, 704, 4.80, k_group=256)
    assert math.isclose(hi_w13, 4.80, abs_tol=1e-6)
    assert math.isclose(hi_w2, 4.80, abs_tol=1e-6)


def test_export_packed_moe_layer_k704_silver_avoids_zero_escape_cliff() -> None:
    """Verify K=704 narrow-K padded W2 avoids 0-escape collapse and beats Gold size."""
    num_e, hidden, inter = 2, 512, 704
    w13 = _make_llm_weight(101, (num_e, 2 * inter, hidden))
    w2 = _make_llm_weight(102, (num_e, hidden, inter))
    # Inject a clear Super Expert on expert 1.
    w2[1] *= 4.0
    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=1,
        super_expert_indices={"layers.0.experts": [1]},
    )

    # Sanity-check Bug 2 directly: naive per-tensor 4.40 on K=704 W2 gives 0 escapes.
    q_naive, _ = allocate_escape_v2_nonlinear_numpy(
        w2[0], np.ones((inter,), dtype=np.float32), k_group=256, target_bpw=4.40
    )
    assert int(np.sum(np.abs(q_naive) >= 8)) == 0

    gold = export_packed_moe_layer(
        "layers.0.experts",
        w13,
        w2,
        super_expert_policy=policy,
        format_version=FORMAT_VERSION_V2,
        k_group=256,
        sinq_iters=4,
        device="cpu",
        target_bpw=None,
    )
    silver = export_packed_moe_layer(
        "layers.0.experts",
        w13,
        w2,
        super_expert_policy=policy,
        format_version=FORMAT_VERSION_V2,
        k_group=256,
        sinq_iters=4,
        device="cpu",
        target_bpw=4.40,
    )

    # Target bpw must take effect (not silently ignored at ~5.10 bpw Gold).
    assert silver.w13_target_bpw is not None
    assert math.isclose(silver.w13_target_bpw, 4.30, abs_tol=1e-4)
    assert silver.w2_target_bpw is not None and silver.w2_target_bpw >= 4.60
    assert silver.physical_packed_bytes < gold.physical_packed_bytes
    assert silver.backbone_effective_bpw is not None
    assert gold.backbone_effective_bpw is not None
    assert silver.backbone_effective_bpw < gold.backbone_effective_bpw - 0.35
    assert math.isclose(silver.backbone_effective_bpw, 4.40, abs_tol=0.06)

    # K=704 W2 must NOT hit the 0-escape cliff.
    assert silver.w2_num_escapes > 0
    assert silver.w2_escape_rate > 0.01
    assert silver.w2_sqnr_db is not None and silver.w2_sqnr_db >= 21.5
    assert silver.w13_sqnr_db is not None and silver.w13_sqnr_db >= 21.5
    assert sum(silver.w13_mode_counts) > 0 and sum(silver.w2_mode_counts) > 0
    total_blks = sum(silver.w13_mode_counts) + sum(silver.w2_mode_counts)
    mode4_frac = (silver.w13_mode_counts[0] + silver.w2_mode_counts[0]) / float(total_blks)
    assert mode4_frac > 0.5

    # Super experts remain 100% lossless BF16 identical to Gold v2.
    np.testing.assert_array_equal(
        silver.tensors["layers.0.experts.super_w13"],
        gold.tensors["layers.0.experts.super_w13"],
    )
    np.testing.assert_array_equal(
        silver.tensors["layers.0.experts.super_w2"],
        gold.tensors["layers.0.experts.super_w2"],
    )

    # Invalid target_bpw / v1 combinations raise cleanly.
    with pytest.raises(ValueError, match="format_version"):
        export_packed_moe_layer(
            "layers.0.experts",
            w13,
            w2,
            format_version=FORMAT_VERSION,
            k_group=256,
            device="cpu",
            target_bpw=4.40,
        )


def test_pack_gold_checkpoint_moe_silver_e2e_full_attn_and_gold_invariance(tmp_path: Path) -> None:
    """End-to-end synthetic Gemma-4-like 2-layer MoE checkpoint at Silver 4.40 vs Gold None."""
    src_dir = tmp_path / "mini_gemma4_moe"
    src_dir.mkdir()

    hidden = 512
    moe_inter = 704  # Exact Gemma 4 narrow-K W2 cliff dimension!
    dense_inter = 256
    vocab = 128
    num_e = 2

    tensors: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": _make_llm_weight(1, (vocab, hidden), 0.03),
        "model.language_model.norm.weight": np.ones((hidden,), dtype=np.float32),
    }

    for layer_idx in (0, 1):
        lp = f"model.language_model.layers.{layer_idx}"
        seed_base = 100 * (layer_idx + 1)
        # Identical weight distributions on layer 0 (sliding) & layer 1 (full_attention)
        # so Full-Attention protection >= 4.60 bpw is directly observable!
        w_q = _make_llm_weight(201, (hidden, hidden))
        w_k = _make_llm_weight(202, (hidden, hidden))
        w_v = _make_llm_weight(203, (hidden, hidden))
        w_o = _make_llm_weight(204, (hidden, hidden))

        w_w13 = _make_llm_weight(seed_base + 10, (num_e, 2 * moe_inter, hidden))
        w_w2 = _make_llm_weight(seed_base + 11, (num_e, hidden, moe_inter))
        w_w2[1] *= 5.0  # Super Expert candidate

        tensors.update(
            {
                f"{lp}.input_layernorm.weight": np.ones((hidden,), dtype=np.float32),
                f"{lp}.self_attn.q_proj.weight": w_q,
                f"{lp}.self_attn.k_proj.weight": w_k,
                f"{lp}.self_attn.v_proj.weight": w_v,
                f"{lp}.self_attn.o_proj.weight": w_o,
                f"{lp}.post_attention_layernorm.weight": np.ones((hidden,), dtype=np.float32),
                f"{lp}.pre_feedforward_layernorm.weight": np.ones((hidden,), dtype=np.float32),
                f"{lp}.pre_feedforward_layernorm_2.weight": np.ones((hidden,), dtype=np.float32),
                f"{lp}.mlp.gate_proj.weight": _make_llm_weight(
                    seed_base + 5, (dense_inter, hidden)
                ),
                f"{lp}.mlp.up_proj.weight": _make_llm_weight(seed_base + 6, (dense_inter, hidden)),
                f"{lp}.mlp.down_proj.weight": _make_llm_weight(
                    seed_base + 7, (hidden, dense_inter)
                ),
                f"{lp}.router.proj.weight": _make_llm_weight(seed_base + 8, (num_e, hidden)),
                f"{lp}.experts.gate_up_proj": w_w13,
                f"{lp}.experts.down_proj": w_w2,
            }
        )

    write_safetensors_file(
        src_dir / "model.safetensors",
        tensors,
        bf16_keys=set(tensors.keys()),
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "tie_word_embeddings": True,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": hidden,
                    "intermediate_size": dense_inter,
                    "moe_intermediate_size": moe_inter,
                    "num_experts": num_e,
                    "num_hidden_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                },
            }
        ),
        encoding="utf-8",
    )

    out_gold_a = tmp_path / "gold_v2_a"
    out_gold_b = tmp_path / "gold_v2_b"
    out_silver = tmp_path / "silver_440"

    manifest_gold_a = pack_gold_checkpoint(
        src_dir,
        out_gold_a,
        format_version=FORMAT_VERSION_V2,
        target_bpw=None,
        max_super_experts=1,
        k_group=256,
        sinq_iters=4,
        device="cpu",
    )
    manifest_gold_b = pack_gold_checkpoint(
        src_dir,
        out_gold_b,
        format_version=FORMAT_VERSION_V2,
        target_bpw=None,
        max_super_experts=1,
        k_group=256,
        sinq_iters=4,
        device="cpu",
    )
    manifest_silver = pack_gold_checkpoint(
        src_dir,
        out_silver,
        format_version=FORMAT_VERSION_V2,
        target_bpw=4.40,
        max_super_experts=1,
        k_group=256,
        sinq_iters=4,
        device="cpu",
    )

    # 1. target_bpw=None is deterministic & byte-identical Gold v2.
    assert "target_bpw" not in manifest_gold_a
    gold_a_entries = {e.name: e for e in iter_safetensors_entries(out_gold_a)}
    gold_b_entries = {e.name: e for e in iter_safetensors_entries(out_gold_b)}
    assert set(gold_a_entries) == set(gold_b_entries)
    for k in gold_a_entries:
        assert load_safetensor_raw_bytes(gold_a_entries[k]) == load_safetensor_raw_bytes(
            gold_b_entries[k]
        )
    assert (
        manifest_gold_a["summary"]["moe_packed_bytes"]
        == manifest_gold_b["summary"]["moe_packed_bytes"]
    )
    assert manifest_gold_a["summary"]["protected_full_attn_layers"] == 0
    assert manifest_gold_a["summary"]["protected_moe_shared_mlp_count"] == 0

    # 2. target_bpw=4.40 actually reaches MoE layers and shrinks MoE packed bytes!
    assert manifest_silver["target_bpw"] == 4.40
    assert manifest_silver["summary"]["packed_moe_layers"] == 2
    assert (
        manifest_silver["summary"]["moe_packed_bytes"]
        < manifest_gold_a["summary"]["moe_packed_bytes"]
    )
    assert (
        manifest_silver["summary"]["moe_backbone_effective_bpw"]
        < manifest_gold_a["summary"]["moe_backbone_effective_bpw"] - 0.35
    )
    assert manifest_silver["summary"]["moe_w2_min_num_escapes"] > 0
    assert manifest_silver["summary"]["moe_w2_min_sqnr_db"] >= 21.5

    for moe_rec in manifest_silver["moe_layers"]:
        assert moe_rec["w2_num_escapes"] > 0
        assert moe_rec["w2_sqnr_db"] >= 21.5
        assert moe_rec["w13_sqnr_db"] >= 21.5
        assert moe_rec["w2_target_bpw"] >= 4.60
        assert math.isclose(moe_rec["w13_target_bpw"], 4.30, abs_tol=1e-4)
        assert moe_rec["effective_bpw"] is not None
        assert moe_rec["backbone_effective_bpw"] is not None

    # 3. Full-Attention protection >= 4.60 bpw on layer 1 vs layer 0 (sliding),
    #    and MoE always-active dense shared MLP protection >= 4.95 bpw on both layers!
    assert manifest_silver["summary"]["protected_full_attn_layers"] == 4
    assert manifest_silver["summary"]["protected_moe_shared_mlp_count"] == 6
    dense_by_name = {r["tensor"]: r for r in manifest_silver["dense_layers"]}
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        swa_rec = dense_by_name[f"model.language_model.layers.0.self_attn.{proj}.weight"]
        fa_rec = dense_by_name[f"model.language_model.layers.1.self_attn.{proj}.weight"]
        assert swa_rec["target_bpw"] == 4.40
        assert fa_rec["target_bpw"] == DEFAULT_FULL_ATTN_MIN_BPW
        # Same weights packed at 4.60 vs 4.40 must yield strictly higher bpw & SQNR!
        assert fa_rec["effective_bpw_esc6"] > swa_rec["effective_bpw_esc6"] + 0.10
        assert fa_rec["sqnr_db"] > swa_rec["sqnr_db"]
        if proj != "o_proj":
            assert swa_rec["sinq_absorbed"] is True
            assert fa_rec["sinq_absorbed"] is True

    for layer_idx in (0, 1):
        lp = f"model.language_model.layers.{layer_idx}"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mlp_rec = dense_by_name[f"{lp}.mlp.{proj}.weight"]
            assert mlp_rec["target_bpw"] == DEFAULT_MOE_SHARED_MLP_MIN_BPW
            assert mlp_rec["num_escapes"] > 0
            assert mlp_rec["effective_bpw_esc6"] >= 4.85
            assert mlp_rec["sqnr_db"] >= 23.5
            assert mlp_rec["sinq_absorbed"] is True
        assert (
            dense_by_name[f"{lp}.mlp.down_proj.weight"]["absorbed_into"]
            == f"{lp}.mlp.up_proj.weight"
        )
        assert (
            dense_by_name[f"{lp}.mlp.gate_proj.weight"]["absorbed_into"]
            == f"{lp}.pre_feedforward_layernorm.weight"
        )

    # 4. embed_tokens bitmap_bf16 and Super Experts remain 100% lossless byte-identical to Gold v2.
    silver_entries = {e.name: e for e in iter_safetensors_entries(out_silver)}
    for k in gold_a_entries:
        if "embed_tokens." in k or ".super_w13" in k or ".super_w2" in k:
            assert load_safetensor_raw_bytes(silver_entries[k]) == load_safetensor_raw_bytes(
                gold_a_entries[k]
            ), f"Lossless throat tensor changed under target_bpw=4.40: {k}"

    # 5. Re-read pack_manifest.json from disk and verify JSON serialization integrity.
    disk_manifest = json.loads((out_silver / "pack_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["summary"]["moe_w2_min_num_escapes"] > 0
    assert disk_manifest["summary"]["moe_w2_min_sqnr_db"] >= 21.5
    assert disk_manifest["summary"]["moe_mode_4b_frac"] > 0.5


def test_export_packed_moe_layer_shared_experts_floor_aware_target_bpw() -> None:
    """Verify quantized v2 shared experts in export_packed_moe_layer use floor-aware pair bpw."""
    num_e, hidden, inter = 1, 512, 704
    w13 = _make_llm_weight(301, (num_e, 2 * inter, hidden))
    w2 = _make_llm_weight(302, (num_e, hidden, inter))
    sh_w13 = _make_llm_weight(303, (2 * inter, hidden))
    sh_w2 = _make_llm_weight(304, (hidden, inter))
    policy = SuperExpertPolicy(enabled=False, quantize_shared_experts=True)

    gold = export_packed_moe_layer(
        "layers.0.experts",
        w13,
        w2,
        shared_w13=sh_w13,
        shared_w2=sh_w2,
        super_expert_policy=policy,
        format_version=FORMAT_VERSION_V2,
        k_group=256,
        sinq_iters=4,
        device="cpu",
        target_bpw=None,
    )
    silver = export_packed_moe_layer(
        "layers.0.experts",
        w13,
        w2,
        shared_w13=sh_w13,
        shared_w2=sh_w2,
        super_expert_policy=policy,
        format_version=FORMAT_VERSION_V2,
        k_group=256,
        sinq_iters=4,
        device="cpu",
        target_bpw=4.40,
    )
    assert silver.shared_mode == "escape_int7_v2"
    assert silver.tensors["layers.0.experts.shared_w2_escape_values"].nbytes > 4
    assert silver.physical_packed_bytes < gold.physical_packed_bytes


def test_is_protected_moe_shared_mlp_tensor_predicate() -> None:
    """Verify MoE always-active dense shared MLP matching & exclusions."""
    # Gemma 4 dense shared MLP tensors
    for proj in ("gate_proj", "up_proj", "down_proj"):
        name = f"model.language_model.layers.12.mlp.{proj}.weight"
        assert _is_protected_moe_shared_mlp_tensor(name, has_moe_layers=True) is True
        assert _is_protected_moe_shared_mlp_tensor(name, has_moe_layers=False) is False

    # Qwen4 / DeepSeek shared_expert projections
    for proj in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
        name = f"model.layers.3.mlp.shared_expert.{proj}.weight"
        assert _is_protected_moe_shared_mlp_tensor(name, has_moe_layers=True) is True
        assert _is_protected_moe_shared_mlp_tensor(name, has_moe_layers=False) is False

    # Exclusions: per-expert / 3D experts / draft / MTP / assistant / dflash / gates / attn
    for excluded in (
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.experts.gate_up_proj",
        "mtp.layers.0.mlp.gate_proj.weight",
        "model.assistant.layers.0.mlp.up_proj.weight",
        "dflash.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
    ):
        assert _is_protected_moe_shared_mlp_tensor(excluded, has_moe_layers=True) is False


def test_pack_gold_checkpoint_dense_model_does_not_protect_mlp_and_mid_bpw_moe(
    tmp_path: Path,
) -> None:
    """Verify dense models stay untouched and MoE target_bpw=4.70 protects shared MLP."""
    hidden = 512
    dense_inter = 256
    vocab = 64

    # 1. Pure dense model (no MoE layers): MLP stays at target_bpw=4.40.
    dense_src = tmp_path / "mini_dense"
    dense_src.mkdir()
    dense_tensors = {
        "model.embed_tokens.weight": _make_llm_weight(401, (vocab, hidden), 0.03),
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.input_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": _make_llm_weight(402, (hidden, hidden)),
        "model.layers.0.self_attn.o_proj.weight": _make_llm_weight(403, (hidden, hidden)),
        "model.layers.0.post_attention_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": _make_llm_weight(404, (dense_inter, hidden)),
        "model.layers.0.mlp.up_proj.weight": _make_llm_weight(405, (dense_inter, hidden)),
        "model.layers.0.mlp.down_proj.weight": _make_llm_weight(406, (hidden, dense_inter)),
    }
    write_safetensors_file(
        dense_src / "model.safetensors", dense_tensors, bf16_keys=set(dense_tensors)
    )
    (dense_src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": hidden,
                "intermediate_size": dense_inter,
                "num_hidden_layers": 1,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    dense_manifest = pack_gold_checkpoint(
        dense_src,
        tmp_path / "dense_440",
        format_version=FORMAT_VERSION_V2,
        target_bpw=4.40,
        k_group=256,
        sinq_iters=4,
        device="cpu",
    )
    assert dense_manifest["summary"]["packed_moe_layers"] == 0
    assert dense_manifest["summary"]["protected_moe_shared_mlp_count"] == 0
    dense_by_name = {r["tensor"]: r for r in dense_manifest["dense_layers"]}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        assert dense_by_name[f"model.layers.0.mlp.{proj}.weight"]["target_bpw"] == 4.40

    # 2. MoE model with target_bpw=4.70 (> 4.60 full-attn floor, < 4.95 shared MLP floor):
    #    protected_full_attn_layers == 0, protected_moe_shared_mlp_count == 3.
    moe_src = tmp_path / "mini_moe_470"
    moe_src.mkdir()
    moe_inter = 512
    num_e = 2
    moe_tensors = {
        **dense_tensors,
        "model.layers.0.mlp.gate.weight": _make_llm_weight(410, (num_e, hidden)),
        "model.layers.0.mlp.experts.gate_up_proj": _make_llm_weight(
            411, (num_e, 2 * moe_inter, hidden)
        ),
        "model.layers.0.mlp.experts.down_proj": _make_llm_weight(412, (num_e, hidden, moe_inter)),
    }
    write_safetensors_file(moe_src / "model.safetensors", moe_tensors, bf16_keys=set(moe_tensors))
    (moe_src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_moe",
                "hidden_size": hidden,
                "intermediate_size": dense_inter,
                "moe_intermediate_size": moe_inter,
                "num_experts": num_e,
                "num_hidden_layers": 1,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    moe_manifest = pack_gold_checkpoint(
        moe_src,
        tmp_path / "moe_470",
        format_version=FORMAT_VERSION_V2,
        target_bpw=4.70,
        max_super_experts=1,
        k_group=256,
        sinq_iters=4,
        device="cpu",
    )
    assert moe_manifest["summary"]["packed_moe_layers"] == 1
    assert moe_manifest["summary"]["protected_full_attn_layers"] == 0
    assert moe_manifest["summary"]["protected_moe_shared_mlp_count"] == 3
    moe_by_name = {r["tensor"]: r for r in moe_manifest["dense_layers"]}
    assert moe_by_name["model.layers.0.self_attn.q_proj.weight"]["target_bpw"] == 4.70
    for proj in ("gate_proj", "up_proj", "down_proj"):
        assert (
            moe_by_name[f"model.layers.0.mlp.{proj}.weight"]["target_bpw"]
            == DEFAULT_MOE_SHARED_MLP_MIN_BPW
        )
