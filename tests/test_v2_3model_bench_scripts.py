"""Pure-CPU unit tests for the 3-model x 3-format BitLoom v2 benchmark script suite.

Covers:
  1. CLI `--help` parsing for all 4 benchmark scripts without heavy GPU/vLLM imports.
  2. Strict Format v2 (`--require-format-v2`) guard rejecting Format v1 checkpoints and
     accepting valid v2 checkpoints (including lossless `bitmap_bf16` vocab layers).
  3. NVFP4 `compressed-tensors` (divisor `1/gs`) vs `modelopt` (multiplier `weight_scale_2`)
     scaling-direction parity and layout auto-detection.
  4. Qwen4 Layer-1 PLE on-demand row-sliced safetensors lookup (BF16 and F8_E4M3).
  5. `export_nvfp4_reference.py` skip predicates, E2M1 nibble packing, SHA256SUMS provenance,
     and `ep_balance_plan.json` generation via `bitloom_vllm.ep_balance`.
  6. Deterministic BF16 OOM feasibility logic, PLE tier resolution, Prometheus APC/alpha
     parsing, and zero `--cpu-offload-gb` enforcement in `bench_v2_matrix_serving.py`.
  7. End-to-end synthetic 3x3 aggregation in `render_v2_chart_spec.py` including `--strict`
     vs `--allow-partial`, SHA-256 mismatch rejection, sanitization blocking, and EN/ZH tables.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
    TENSOR_SUFFIX_LUT4_SEL,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    iter_safetensors_entries,
    write_safetensors_file,
)
from bitloom_vllm.ep_balance import EPBalancePlan  # noqa: E402

from bench import bench_v2_matrix_accuracy as acc_mod  # noqa: E402
from bench import bench_v2_matrix_serving as srv_mod  # noqa: E402
from bench import export_nvfp4_reference as exp_mod  # noqa: E402
from bench import render_v2_chart_spec as rnd_mod  # noqa: E402

# ---------------------------------------------------------------------------
# 1. CLI --help tests across all 4 scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_relpath,extra_args",
    [
        ("bench/export_nvfp4_reference.py", ["--help"]),
        ("bench/export_nvfp4_reference.py", ["nvfp4", "--help"]),
        ("bench/export_nvfp4_reference.py", ["ep-plan", "--help"]),
        ("bench/bench_v2_matrix_accuracy.py", ["--help"]),
        ("bench/bench_v2_matrix_serving.py", ["--help"]),
        ("bench/render_v2_chart_spec.py", ["--help"]),
    ],
)
def test_all_four_scripts_cli_help(script_relpath: str, extra_args: list[str]) -> None:
    script = _REPO_ROOT / script_relpath
    assert script.is_file(), f"Missing script: {script}"
    proc = subprocess.run(
        [sys.executable, str(script), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_relpath} failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


# ---------------------------------------------------------------------------
# 2. Format v2 guard (`--require-format-v2`) rejects v1 and accepts valid v2
# ---------------------------------------------------------------------------


def _write_synthetic_bitloom_ckpt(
    dst: Path,
    *,
    format_version: str,
    gold_version: str,
    include_v1_backbone_offsets: bool,
    include_v2_backbone_offsets: bool,
    include_bitmap_vocab: bool = True,
    all_bitmap_bf16: bool = False,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "gemma4",
        "quantization_config": {
            "quant_method": "bitloom",
            "format_version": format_version,
        },
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    bcfg = {
        "format_version": format_version,
        "activation_dtype": "bf16",
        "metadata": {
            "format_version": format_version,
            "gold_version": gold_version,
            "all_bitmap_bf16": all_bitmap_bf16,
        },
    }
    (dst / "bitloom_config.json").write_text(json.dumps(bcfg, indent=2), encoding="utf-8")
    manifest = {
        "format_version": format_version,
        "gold_version": gold_version,
        "all_bitmap_bf16": all_bitmap_bf16,
        "lm_head_bitmap_bf16": include_bitmap_vocab,
        "summary": {
            "effective_packed_bpw": 5.6038,
            "dense_weighted_sqnr_db": 26.317,
            "moe_backbone_params": 1000,
            "dense_params": 500,
            "moe_packed_bytes": 625,
            "dense_packed_bytes": 310,
            "gpu_resident_bytes": 1024,
            "host_offload_ngram_bytes": 0,
        },
    }
    (dst / "pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    arrays: dict[str, np.ndarray] = {}
    if not all_bitmap_bf16:
        p = "model.language_model.layers.0.self_attn.q_proj"
        arrays[f"{p}.{TENSOR_SUFFIX_MAIN_PLANE}"] = np.zeros((4, 1, 32), dtype=np.uint32)
        arrays[f"{p}.{TENSOR_SUFFIX_ESCAPE_VALUES}"] = np.zeros((16,), dtype=np.uint8)
        arrays[f"{p}.{TENSOR_SUFFIX_ROW_SCALE}"] = np.ones((4,), dtype=np.float32)
        if include_v1_backbone_offsets:
            arrays[f"{p}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"] = np.zeros((5,), dtype=np.uint32)
        if include_v2_backbone_offsets:
            arrays[f"{p}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"] = np.zeros((2,), dtype=np.uint32)
            arrays[f"{p}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"] = np.zeros((5,), dtype=np.uint16)

    if include_bitmap_vocab:
        vp = "model.language_model.embed_tokens"
        arrays[f"{vp}.{TENSOR_SUFFIX_SIGN_MANT}"] = np.zeros((8, 64), dtype=np.uint8)
        # bitmap_bf16 vocab layers legally keep .block_escape_offsets (no .main_plane)
        arrays[f"{vp}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"] = np.zeros((9,), dtype=np.uint32)

    write_safetensors_file(dst / "model.bitloom.safetensors", arrays)


def test_format_v2_guard_accepts_v2_and_rejects_v1(tmp_path: Path) -> None:
    v2_dir = tmp_path / "valid_v2"
    _write_synthetic_bitloom_ckpt(
        v2_dir,
        format_version="0.2",
        gold_version="2.0",
        include_v1_backbone_offsets=False,
        include_v2_backbone_offsets=True,
        include_bitmap_vocab=True,
    )
    info = acc_mod.validate_bitloom_v2_checkpoint(v2_dir)
    assert info["format_version"] == "0.2"
    assert info["gold_version"] == "2.0"
    assert info["verified_lossy_prefixes"] == 1

    # Reject legacy v1 metadata
    v1_dir = tmp_path / "legacy_v1"
    _write_synthetic_bitloom_ckpt(
        v1_dir,
        format_version="0.1",
        gold_version="1.0",
        include_v1_backbone_offsets=True,
        include_v2_backbone_offsets=False,
    )
    with pytest.raises(acc_mod.FormatVersionGuardError, match="0.2"):
        acc_mod.validate_bitloom_v2_checkpoint(v1_dir)

    # CLI exit code 2 on v1 with --require-format-v2
    rc = acc_mod.main(
        [
            "--model",
            "gemma4-26b",
            "--format",
            "bitloom-v2",
            "--model-dir",
            str(v1_dir),
            "--require-format-v2",
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc == 2

    # Reject disguised v2 metadata with legacy v1 .block_escape_offsets on lossy layer
    spoof_dir = tmp_path / "spoof_v1_tensors"
    _write_synthetic_bitloom_ckpt(
        spoof_dir,
        format_version="0.2",
        gold_version="2.0",
        include_v1_backbone_offsets=True,
        include_v2_backbone_offsets=True,
    )
    with pytest.raises(acc_mod.FormatVersionGuardError, match="block_escape_offsets"):
        acc_mod.validate_bitloom_v2_checkpoint(spoof_dir)

    # Draft checkpoint guard requires all_bitmap_bf16=True
    draft_dir = tmp_path / "draft_v2"
    _write_synthetic_bitloom_ckpt(
        draft_dir,
        format_version="0.2",
        gold_version="2.0",
        include_v1_backbone_offsets=False,
        include_v2_backbone_offsets=False,
        all_bitmap_bf16=True,
    )
    draft_info = acc_mod.validate_bitloom_v2_checkpoint(draft_dir, is_draft=True)
    assert draft_info["all_bitmap_bf16"] is True
    with pytest.raises(acc_mod.FormatVersionGuardError, match="all_bitmap_bf16"):
        acc_mod.validate_bitloom_v2_checkpoint(v2_dir, is_draft=True)


def test_format_v3_guard_accepts_lut4_silver_and_rejects_incomplete(tmp_path: Path) -> None:
    def _write_v3_silver(dst: Path, *, drop_lut4_sel: bool = False) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4",
                    "quantization_config": {"quant_method": "bitloom", "format_version": "0.3"},
                }
            ),
            encoding="utf-8",
        )
        (dst / "bitloom_config.json").write_text(
            json.dumps(
                {
                    "format_version": "0.3",
                    "activation_dtype": "bf16",
                    "metadata": {"format_version": "0.3", "gold_version": "3.0"},
                }
            ),
            encoding="utf-8",
        )
        (dst / "pack_manifest.json").write_text(
            json.dumps({"format_version": "0.3", "gold_version": "3.0"}),
            encoding="utf-8",
        )
        dense_p = "model.language_model.layers.0.self_attn.q_proj"
        moe_p = "model.language_model.layers.0.experts.w13"
        arrays: dict[str, np.ndarray] = {
            f"{dense_p}.{TENSOR_SUFFIX_LUT5_MAG}": np.zeros((1, 1, 32, 4), dtype=np.uint32),
            f"{dense_p}.{TENSOR_SUFFIX_LUT5_SIGN}": np.zeros((1, 1, 32), dtype=np.uint32),
            f"{dense_p}.{TENSOR_SUFFIX_LUT5_SEL}": np.zeros((1, 1, 16), dtype=np.uint8),
            f"{dense_p}.{TENSOR_SUFFIX_LUT5_ROW_SCALE}": np.ones((16,), dtype=np.float32),
            f"{moe_p}.{TENSOR_SUFFIX_LUT4_NIB}": np.zeros((2, 1, 1, 32, 4), dtype=np.uint32),
            f"{moe_p}.{TENSOR_SUFFIX_LUT4_ROW_SCALE}": np.ones((2, 16), dtype=np.float32),
        }
        if not drop_lut4_sel:
            arrays[f"{moe_p}.{TENSOR_SUFFIX_LUT4_SEL}"] = np.zeros((2, 1, 1, 11), dtype=np.uint32)
        write_safetensors_file(dst / "model.bitloom.safetensors", arrays)

    ok_dir = tmp_path / "valid_v3_silver"
    _write_v3_silver(ok_dir, drop_lut4_sel=False)
    info = acc_mod.validate_bitloom_v3_checkpoint(ok_dir)
    assert info["format_version"] == "0.3"
    assert info["verified_lut5_sel_prefixes"] == 1
    assert info["verified_lut4_silver_prefixes"] == 1
    assert info["verified_lossy_prefixes"] == 2

    bad_dir = tmp_path / "incomplete_v3_silver"
    _write_v3_silver(bad_dir, drop_lut4_sel=True)
    with pytest.raises(acc_mod.FormatVersionGuardError, match="lut4_silver"):
        acc_mod.validate_bitloom_v3_checkpoint(bad_dir)

    guard = srv_mod.check_startup_log_v2_guard(
        "Loaded BitLoom lut4_silver MoE kernel (format_version=0.3)",
        require_v2=True,
    )
    assert guard["v2_fused_detected"] is True
    assert guard["v1_fallback_detected"] is False


# ---------------------------------------------------------------------------
# 3. NVFP4 compressed-tensors (1/gs) vs modelopt (* scale_2) scaling parity
# ---------------------------------------------------------------------------


def test_nvfp4_compressed_tensors_vs_modelopt_scaling_direction(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    e2m1_vals = np.array(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=np.float32,
    )
    raw_fp4 = rng.choice(e2m1_vals, size=(8, 32)).astype(np.float32)
    packed = exp_mod.pack_fp4_e2m1_nibbles_numpy(raw_fp4)
    unpacked = exp_mod.unpack_fp4_e2m1_nibbles_numpy(packed)
    assert np.allclose(unpacked, raw_fp4, atol=0.0)

    # Group-16 block scales [8, 2] and global multiplier scale2 = 0.025 (divisor gs_inv = 40.0)
    block_scales = rng.uniform(0.25, 4.0, size=(8, 2)).astype(np.float32)
    scale_2 = np.float32(0.025)
    gs_inv = np.float32(1.0) / scale_2

    w_ct = acc_mod.dequantize_nvfp4_numpy(
        packed, block_scales, gs_inv, layout="compressed-tensors", group_size=16
    )
    w_mo = acc_mod.dequantize_nvfp4_numpy(
        packed, block_scales, scale_2, layout="modelopt", group_size=16
    )
    np.testing.assert_allclose(w_ct, w_mo, rtol=1e-6, atol=1e-7)

    # Verify wrong scaling direction diverges by gs_inv^2 = 1600x
    w_wrong = acc_mod.dequantize_nvfp4_numpy(
        packed, block_scales, scale_2, layout="compressed-tensors", group_size=16
    )
    ratio = float(np.mean(np.abs(w_wrong)) / max(float(np.mean(np.abs(w_mo))), 1e-12))
    assert abs(ratio - float(gs_inv**2)) < 1e-2

    # Layout auto-detection from config.json
    ct_dir = tmp_path / "ct"
    ct_dir.mkdir()
    (ct_dir / "config.json").write_text(
        json.dumps({"quantization_config": exp_mod.build_compressed_tensors_quant_config()}),
        encoding="utf-8",
    )
    assert acc_mod.detect_nvfp4_layout(ct_dir) == "compressed-tensors"

    mo_dir = tmp_path / "mo"
    mo_dir.mkdir()
    (mo_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "modelopt"}}),
        encoding="utf-8",
    )
    assert acc_mod.detect_nvfp4_layout(mo_dir) == "modelopt"


# ---------------------------------------------------------------------------
# 4. Qwen4 PLE on-demand row-sliced lookup (BF16 & F8_E4M3)
# ---------------------------------------------------------------------------


def test_qwen4_ple_on_demand_row_sliced_lookup(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    shard0 = rng.standard_normal((16, 8)).astype(np.float32)
    shard1 = rng.standard_normal((16, 8)).astype(np.float32)

    bf_dir = tmp_path / "ple_bf16"
    bf_dir.mkdir()
    tmpl = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_id}.weight"
    write_safetensors_file(
        bf_dir / "model.safetensors",
        {tmpl.format(shard_id=0): shard0, tmpl.format(shard_id=1): shard1},
        bf16_keys={tmpl.format(shard_id=0), tmpl.format(shard_id=1)},
    )
    entries = {e.name: e for e in iter_safetensors_entries(bf_dir)}
    rows = acc_mod.read_ple_rows_from_safetensors(entries, tmpl, [0, 1, 0], [3, 12, 3])
    assert rows.shape == (3, 8)
    np.testing.assert_allclose(rows[0], shard0[3], rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(rows[1], shard1[12], rtol=1e-2, atol=2e-2)
    np.testing.assert_array_equal(rows[0], rows[2])

    # Verify F8_E4M3 PLE shard + weight_scale on-demand dequantization
    fp8_dir = tmp_path / "ple_fp8"
    fp8_dir.mkdir()
    # FP8 E4M3 byte 0x38 == 1.0, 0x40 == 2.0
    raw_u8 = np.full((8, 8), 0x40, dtype=np.uint8)
    raw_u8[2, :] = 0x38
    scale_f32 = np.full((8,), 0.5, dtype=np.float32)
    scale_f32[2] = 3.0
    w_key = tmpl.format(shard_id=0)
    s_tmpl = (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        "shard_{shard_id}.weight_scale"
    )
    s_key = s_tmpl.format(shard_id=0)
    header = {
        w_key: {"dtype": "F8_E4M3", "shape": [8, 8], "data_offsets": [0, 64]},
        s_key: {"dtype": "F32", "shape": [8], "data_offsets": [64, 96]},
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    fp8_path = fp8_dir / "model.safetensors"
    fp8_path.write_bytes(
        len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + raw_u8.tobytes() + scale_f32.tobytes()
    )
    fp8_entries = {e.name: e for e in iter_safetensors_entries(fp8_dir)}
    fp8_rows = acc_mod.read_ple_rows_from_safetensors(
        fp8_entries, tmpl, [0, 0], [0, 2], scale_key_template=s_tmpl
    )
    np.testing.assert_allclose(fp8_rows[0], np.full((8,), 1.0, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(fp8_rows[1], np.full((8,), 3.0, dtype=np.float32), atol=1e-6)


# ---------------------------------------------------------------------------
# 5. export_nvfp4_reference skip rules, SHA256SUMS, and EP balance plan
# ---------------------------------------------------------------------------


def test_export_nvfp4_skip_rules_sha256_and_ep_plan(tmp_path: Path) -> None:
    for skip_name in (
        "lm_head",
        "model.language_model.embed_tokens",
        "model.visual.blocks.0.attn.qkv",
        "mtp.layers.0.self_attn.q_proj",
        "model.layers.4.mhc_attn",
        "model.layers.4.mhc_ffn",
        "model.loop_gate",
    ):
        assert exp_mod.should_skip_nvfp4_linear(skip_name), skip_name
    for keep_name in (
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.mlp.down_proj",
    ):
        assert not exp_mod.should_skip_nvfp4_linear(keep_name), keep_name

    ct_cfg = exp_mod.build_compressed_tensors_quant_config()
    for pat in ("re:.*mhc_attn.*", "re:.*mhc_ffn.*", "re:.*loop_gate.*"):
        assert pat in ct_cfg["ignore"]
    parsed_nv = exp_mod.build_parser().parse_args(
        ["nvfp4", "--bf16-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    )
    assert parsed_nv.trust_remote_code is True

    # SHA256SUMS + provenance verification + tamper rejection
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    sums = exp_mod.write_sha256sums(ckpt)
    assert "config.json" in sums
    prov = acc_mod.compute_checkpoint_provenance(ckpt)
    assert len(prov["artifact_sha256"]) == 64 and prov["has_sha256sums"] is True
    (ckpt / "config.json").write_text('{"model_type": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        acc_mod.compute_checkpoint_provenance(ckpt)

    # EP=2 balance plan solver disperses Super Experts evenly across ranks
    rng = np.random.default_rng(42)
    routes = rng.integers(0, 16, size=(60, 4), dtype=np.int32)
    plan = exp_mod.build_ep_plan_from_routing_traces(
        {"model.language_model.layers.0.experts": routes},
        num_experts_by_layer={"model.language_model.layers.0.experts": 16},
        ep_size=2,
        super_experts_by_layer={"model.language_model.layers.0.experts": [0, 1]},
        tokens_per_step=3,
    )
    saved = plan.save(tmp_path / "ep_plan_dir")
    reloaded = EPBalancePlan.load(saved)
    rank_map = reloaded.resolve_layer_map("model.language_model.layers.0.experts", ep_size=2)
    assert rank_map is not None
    assert rank_map[0] != rank_map[1]


# ---------------------------------------------------------------------------
# 6. Serving OOM deterministic pre-check, PLE tiering, APC & no-offload guard
# ---------------------------------------------------------------------------


def test_serving_oom_determinism_ple_tier_and_prom_metrics(tmp_path: Path) -> None:
    # Gemma 4 26B BF16 (46.98 GiB) exceeds both 32 GiB and 40 GiB
    g4_5090 = srv_mod.evaluate_vram_feasibility(
        46.98, device_profile="sm120-1x32gb", parallel="tp1"
    )
    assert g4_5090["fits"] is False and g4_5090["status"] == "oom_exceeds_vram"
    g4_3080 = srv_mod.evaluate_vram_feasibility(46.98, device_profile="sm86-2x20gb", parallel="tp2")
    assert g4_3080["fits"] is False and g4_3080["status"] == "oom_exceeds_vram"

    # Qwen4-35B BF16 (67.69 GiB GPU resident after 38.15 GiB host PLE) -> OOM on both
    q4_3080 = srv_mod.evaluate_vram_feasibility(67.69, device_profile="sm86-2x20gb", parallel="ep2")
    assert q4_3080["fits"] is False and q4_3080["status"] == "oom_exceeds_vram"

    # Qwen3.5-4B BF16 (8.06 GiB) fits both hardware profiles
    q35_5090 = srv_mod.evaluate_vram_feasibility(
        8.06, device_profile="sm120-1x32gb", parallel="tp1"
    )
    assert q35_5090["fits"] is True and q35_5090["status"] == "ok"

    # BitLoom v2 Gemma 4 (17.54 + 0.59 draft) fits both profiles
    v2_5090 = srv_mod.evaluate_vram_feasibility(
        17.54, device_profile="sm120-1x32gb", parallel="tp1", draft_weight_gib=0.59
    )
    assert v2_5090["fits"] is True

    # vllm serve command must NEVER contain --cpu-offload-gb
    cmd, env, mode = srv_mod.build_vllm_serve_command(
        vllm_bin="vllm",
        model_slug="qwen4-35b",
        fmt="bitloom-v2",
        model_dir=tmp_path,
        draft_dir=tmp_path,
        spec_mode="dflash7",
        parallel="ep2",
        auto_kv="fill",
        ple_tier="auto",
        port=8192,
        served_name="qwen4-35b",
        max_model_len=131072,
        max_num_seqs=64,
        gpu_mem_util=0.90,
        host_avail_gib=64.0,
    )
    assert "--cpu-offload-gb" not in cmd
    assert env["VLLM_BITLOOM_AUTO_KV"] == "fill"
    assert env["VLLM_BITLOOM_ENGRAM_TIER"] == "ram" and mode == "ram_only"

    env_low, mode_low = srv_mod.resolve_ple_tier_env("qwen4-35b", "auto", host_avail_gib=32.0)
    assert mode_low == "ram_nvme_tiered" and env_low["VLLM_BITLOOM_ENGRAM_ALLOW_SSD"] == "1"

    # Startup log guard rejects v1 fallback
    with pytest.raises(acc_mod.FormatVersionGuardError):
        srv_mod.check_startup_log_v2_guard("using escape_int6_bf16_fallback", require_v2=True)
    ok_log = srv_mod.check_startup_log_v2_guard(
        "bitloom_execution_mode=escape_int7_v2_fused format_version=0.2", require_v2=True
    )
    assert ok_log["v2_fused_detected"] is True and ok_log["afp8_prefill_active"] is False

    # Prometheus spec acceptance & APC hit delta parsing
    m0 = srv_mod.parse_prom_metrics(
        "vllm:spec_decode_num_drafts_total 10\n"
        "vllm:spec_decode_num_draft_tokens_total 20\n"
        "vllm:spec_decode_num_accepted_tokens_total 18\n"
        "vllm:prefix_cache_hits_total 5\n"
    )
    m1 = srv_mod.parse_prom_metrics(
        "vllm:spec_decode_num_drafts_total 60\n"
        "vllm:spec_decode_num_draft_tokens_total 120\n"
        "vllm:spec_decode_num_accepted_tokens_total 116\n"
        "vllm:prefix_cache_hits_total 5\n"
    )
    diff = srv_mod.diff_prom_metrics(m0, m1)
    assert diff["spec_alpha_pct"] == 98.0
    assert diff["prefix_cache_hits_delta"] == 0

    # CLI serving guard rejects v1 checkpoint with exit code 2
    v1_dir = tmp_path / "srv_v1"
    _write_synthetic_bitloom_ckpt(
        v1_dir,
        format_version="0.1",
        gold_version="1.0",
        include_v1_backbone_offsets=True,
        include_v2_backbone_offsets=False,
    )
    rc_v1 = srv_mod.main(
        [
            "--device-profile",
            "sm120-1x32gb",
            "--model",
            "gemma4-26b",
            "--format",
            "bitloom-v2",
            "--model-dir",
            str(v1_dir),
            "--require-format-v2",
            "--out-json",
            str(tmp_path / "srv_v1.json"),
        ]
    )
    assert rc_v1 == 2


def test_serving_cli_oom_precheck_emits_deterministic_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bf_dir = tmp_path / "gemma4_bf16"
    bf_dir.mkdir()
    (bf_dir / "config.json").write_text('{"model_type": "gemma4"}\n', encoding="utf-8")
    write_safetensors_file(
        bf_dir / "model.safetensors",
        {"model.language_model.embed_tokens.weight": np.zeros((4, 4), dtype=np.float32)},
        bf16_keys={"model.language_model.embed_tokens.weight"},
    )
    monkeypatch.setattr(
        srv_mod,
        "compute_physical_ledger",
        lambda *_a, **_kw: {"gpu_resident_gib": 46.98, "host_offload_ple_gib": 0.0},
    )
    out_json = tmp_path / "oom_gemma4_bf16.json"
    rc = srv_mod.main(
        [
            "--device-profile",
            "sm120-1x32gb",
            "--model",
            "gemma4-26b",
            "--format",
            "bf16",
            "--model-dir",
            str(bf_dir),
            "--parallel",
            "tp1",
            "--skip-oom-probe",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["serving"]["status"] == "oom_exceeds_vram"
    assert doc["serving"]["required_gpu_weight_gib"] == 46.98
    assert doc["serving"]["available_vram_gib"] == 32.0


# ---------------------------------------------------------------------------
# 7. render_v2_chart_spec.py end-to-end 3x3 synthesis, sanitization, EN/ZH MD
# ---------------------------------------------------------------------------


def _populate_synthetic_3x3_dir(in_dir: Path) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    models = [
        ("gemma4-26b", "gemma-4-26b-a4b", 46.98, 16.40, 17.54, 0.0, 29, "mtp2"),
        ("qwen4-35b", "qwen4-35b-a3b", 67.69, 24.57, 24.85, 38.15, 16, "dflash7"),
        ("qwen35-4b", "qwen3.5-4b", 8.06, 2.85, 3.76, 0.0, 16, "mtp1"),
    ]
    for m_slug, m_id, bf_gib, nv_gib, v2_gib, ple_gib, reg_tot, spec_mode in models:
        for fmt_slug, fmt_id, gib, bpw, dppl, kl, top1, sqnr in [
            ("bf16", "bf16", bf_gib, 16.0, 0.0, 0.0, 100.0, None),
            ("nvfp4", "nvfp4", nv_gib, 4.5, 3.81, 0.052, 74.2, 20.55),
            ("bitloom-v2", "bitloom_v2", v2_gib, 5.4, 0.0044, 0.015, 95.8, 26.20),
        ]:
            sha = (f"{m_slug}_{fmt_slug}_" + "a" * 64)[:64]
            off_doc: dict[str, Any] = {
                "model": m_slug,
                "model_id": m_id,
                "format": fmt_slug,
                "format_id": fmt_id,
                "format_version": "0.2" if fmt_slug == "bitloom-v2" else None,
                "provenance": {"artifact_sha256": sha},
                "weights": {
                    "total_disk_gb": round((gib + ple_gib) * 1.0737, 2),
                    "total_disk_gib": round(gib + ple_gib, 2),
                    "gpu_resident_gb": round(gib * 1.0737, 2),
                    "gpu_resident_gib": gib,
                    "host_offload_ple_gib": (
                        ple_gib if fmt_slug != "nvfp4" else round(ple_gib / 2, 2)
                    ),
                    "host_offload_dtype": (
                        ("F8_E4M3" if fmt_slug == "nvfp4" else "BF16") if ple_gib > 0 else None
                    ),
                    "effective_packed_bpw": bpw,
                    "backbone_lossy_bpw": 4.95 if fmt_slug == "bitloom-v2" else bpw,
                    "compression_ratio_vs_bf16": round(bf_gib / gib, 2),
                    "dense_weighted_sqnr_db": sqnr,
                    "throat_0ulp_verified": fmt_slug != "nvfp4",
                },
                "offline_accuracy": {
                    "eval_tokens": 5166,
                    "activation_precision": "w4a16" if fmt_slug == "nvfp4" else "bf16",
                    "ppl": 12.0 + dppl,
                    "delta_ppl_vs_bf16": dppl,
                    "kl_mean": kl,
                    "kl_p95": kl * 4.0,
                    "top1_match_pct": top1,
                    "tech_zh_ppl": 18.0 + dppl,
                    "python_code_ppl": 3.1 + dppl,
                    "w4a4_variant": {
                        "applicable": fmt_slug == "nvfp4",
                        "ppl": (12.0 + dppl * 1.6) if fmt_slug == "nvfp4" else None,
                        "delta_ppl_vs_bf16": round(dppl * 1.6, 4) if fmt_slug == "nvfp4" else None,
                        "kl_mean": round(kl * 1.3, 4) if fmt_slug == "nvfp4" else None,
                        "kl_p95": round(kl * 5.0, 4) if fmt_slug == "nvfp4" else None,
                        "top1_match_pct": 70.1 if fmt_slug == "nvfp4" else None,
                    },
                },
            }
            (in_dir / f"offline_{m_slug}_{fmt_slug}.json").write_text(
                json.dumps(off_doc, indent=2), encoding="utf-8"
            )

            for prof_slug, prof_id, avail_gib, par_lbl in [
                ("sm120-1x32gb", "sm120_1x32gb", 32.0, "TP=1"),
                ("sm86-2x20gb", "sm86_2x20gb", 40.0, "EP=2 (ep_balance_v1)"),
            ]:
                is_oom = gib + 1.0 > avail_gib
                srv_blk: dict[str, Any] = (
                    {
                        "status": "oom_exceeds_vram",
                        "oom_reason": f"{gib:.2f} GiB > {avail_gib:.0f} GiB",
                        "required_gpu_weight_gib": gib,
                        "available_vram_gib": avail_gib,
                        "parallel": par_lbl,
                        "afp8_prefill_active": False,
                        "ple_tier_mode": None,
                    }
                    if is_oom
                    else {
                        "status": "ok",
                        "oom_reason": None,
                        "required_gpu_weight_gib": gib,
                        "available_vram_gib": avail_gib,
                        "parallel": par_lbl,
                        "afp8_prefill_active": False,
                        "ple_tier_mode": "ram_only" if ple_gib > 0 else None,
                        "model_memory_gib_per_gpu": round(
                            gib / (1 if prof_slug.startswith("sm120") else 2), 2
                        ),
                        "kv_cache_tokens_128k": 340000 if fmt_slug == "bitloom-v2" else 300000,
                        "kv_concurrency_128k_x": 2.59,
                        "code_b1_decode_tps": 310.0 if fmt_slug == "bitloom-v2" else 280.0,
                        "code_b1_ttft_ms": 40.0,
                        "prose_b1_decode_tps": 270.0,
                        "b4_e2e_tps": 720.0,
                        "b8_e2e_tps": 1120.0,
                        "vqa_8item_mean_tps": 350.0,
                        "vqa_1024_decode_tps": 305.0,
                        "spec_alpha_pct": 97.5,
                        "spec_off_code_b1_tps": 135.0,
                        "regression_passed": reg_tot if fmt_slug != "nvfp4" else reg_tot - 1,
                        "regression_total": reg_tot,
                    }
                )
                srv_doc = {
                    "device_profile": prof_slug,
                    "hardware_profile_id": prof_id,
                    "model": m_slug,
                    "model_id": m_id,
                    "format": fmt_slug,
                    "format_id": fmt_id,
                    "format_version": "0.2" if fmt_slug == "bitloom-v2" else None,
                    "spec_mode": spec_mode,
                    "provenance": {"artifact_sha256": sha},
                    "serving": srv_blk,
                }
                (in_dir / f"serving_{prof_slug}_{m_slug}_{fmt_slug}_{spec_mode}.json").write_text(
                    json.dumps(srv_doc, indent=2), encoding="utf-8"
                )


def test_render_chart_spec_end_to_end_and_sanitization_gate(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    _populate_synthetic_3x3_dir(in_dir)

    out_spec = tmp_path / "out" / "v2-3model-chart-spec.json"
    out_en = tmp_path / "out" / "tables_en.md"
    out_zh = tmp_path / "out" / "tables_zh.md"

    spec = rnd_mod.render_and_write(
        in_dir, out_spec, out_md_en=out_en, out_md_zh=out_zh, strict=True
    )
    assert out_spec.is_file() and out_en.is_file() and out_zh.is_file()
    assert spec["schema_version"] == rnd_mod.SCHEMA_VERSION
    assert spec["sanitization_check"]["passed"] is True
    assert len(spec["poster_cards"]) == 5
    assert spec["poster_cards"][0]["derived_kpis"]["flagship_regression_pass"] == "100% PASS"

    en_text = out_en.read_text(encoding="utf-8")
    zh_text = out_zh.read_text(encoding="utf-8")
    assert "OOM (47.0 GiB > 32 GiB)" in en_text
    assert "Block 2" in en_text and "Block 2" in zh_text
    assert "通过" in zh_text and "PASS" in en_text

    # Partial matrix rejected in --strict mode, accepted in --allow-partial
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "offline_qwen35-4b_bf16.json").write_text(
        (in_dir / "offline_qwen35-4b_bf16.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(rnd_mod.ChartSpecValidationError, match="Incomplete"):
        rnd_mod.build_chart_spec(partial_dir, strict=True)
    partial_spec = rnd_mod.build_chart_spec(partial_dir, strict=False)
    assert partial_spec["schema_version"] == rnd_mod.SCHEMA_VERSION

    # Provenance SHA-256 mismatch blocked
    bad_sha_dir = tmp_path / "bad_sha"
    _populate_synthetic_3x3_dir(bad_sha_dir)
    srv_f = bad_sha_dir / "serving_sm120-1x32gb_qwen35-4b_bitloom-v2_mtp1.json"
    srv_obj = json.loads(srv_f.read_text(encoding="utf-8"))
    srv_obj["provenance"]["artifact_sha256"] = "0" * 64
    srv_f.write_text(json.dumps(srv_obj, indent=2), encoding="utf-8")
    with pytest.raises(rnd_mod.ChartSpecValidationError, match="SHA-256 mismatch"):
        rnd_mod.build_chart_spec(bad_sha_dir, strict=True)

    # Sanitization gate intercepts private path, ticket ID, consumer GPU name, and v1 comparison
    tainted_dir = tmp_path / "tainted"
    _populate_synthetic_3x3_dir(tainted_dir)
    t_file = tainted_dir / "serving_sm120-1x32gb_gemma4-26b_bf16_mtp2.json"
    t_obj = json.loads(t_file.read_text(encoding="utf-8"))
    t_obj["serving"]["oom_reason"] = (
        "Failed on " + "RT" + "X 5090 at " + "/ho" + "me/dev/weights (" + "W0" + "95)"
    )
    t_file.write_text(json.dumps(t_obj, indent=2), encoding="utf-8")
    blocked_out = tmp_path / "blocked.json"
    with pytest.raises(rnd_mod.SanitizationGateError, match="Sanitization gate blocked"):
        rnd_mod.render_and_write(tainted_dir, blocked_out, strict=True)
    assert not blocked_out.exists()

    # CLI exit code 0 on valid strict run and 2 on tainted run
    cli_spec = tmp_path / "cli_out" / "spec.json"
    assert (
        rnd_mod.main(
            [
                "--input-dir",
                str(in_dir),
                "--out-spec",
                str(cli_spec),
                "--strict",
            ]
        )
        == 0
    )
    assert cli_spec.is_file()
    assert (
        rnd_mod.main(
            [
                "--input-dir",
                str(tainted_dir),
                "--out-spec",
                str(tmp_path / "cli_blocked.json"),
                "--strict",
            ]
        )
        == 2
    )


def test_sensenova_loop_9b_accuracy_and_nvfp4_hooks(tmp_path: Path) -> None:
    assert "sensenova-loop-9b" in acc_mod.MODEL_SPECS
    spec = acc_mod.MODEL_SPECS["sensenova-loop-9b"]
    assert spec["chart_model_id"] == "sensenova-loop-9b"
    assert spec["is_moe"] is False

    # mhc_attn / mhc_ffn parameters stay FP32; regular projections cast to BF16
    assert acc_mod._should_keep_fp32_param("mhc_attn.weight") is True
    assert acc_mod._should_keep_fp32_param("mhc_ffn.bias") is True
    assert acc_mod._should_keep_fp32_param("self_attn.q_proj.weight") is False
    assert acc_mod._should_keep_fp32_param("linear_attn.in_proj_qkv.weight") is False

    # export_nvfp4_reference skips hidden dotfiles and parses --device-map
    src_dir = tmp_path / "src_ckpt"
    dst_dir = tmp_path / "dst_ckpt"
    src_dir.mkdir()
    dst_dir.mkdir()
    (src_dir / ".msc").write_text("hidden", encoding="utf-8")
    (src_dir / ".mv").write_text("hidden", encoding="utf-8")
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "modeling_sensenova_loop.py").write_text("# code\n", encoding="utf-8")
    exp_mod._copy_aux_files(src_dir, dst_dir)
    assert not (dst_dir / ".msc").exists()
    assert not (dst_dir / ".mv").exists()
    assert (dst_dir / "tokenizer.json").is_file()
    assert (dst_dir / "modeling_sensenova_loop.py").is_file()

    parsed = exp_mod.build_parser().parse_args(
        [
            "nvfp4",
            "--bf16-dir",
            str(src_dir),
            "--output-dir",
            str(dst_dir),
            "--device-map",
            "auto",
        ]
    )
    assert parsed.device_map == "auto"
