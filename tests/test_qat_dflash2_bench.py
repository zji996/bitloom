"""Pure-CPU unit tests for `scripts/bench_qat_dflash2.py` and `F8_E4M3` safetensors decoding."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import bench_qat_dflash2 as bench  # noqa: E402
import check_sanitization as sanitizer  # noqa: E402
from bitloom_core.bitmap_fp8 import fp8_e4m3_u8_to_bf16_u16  # noqa: E402
from bitloom_packer.encoders.bitmap_fp8 import float32_to_fp8_e4m3_u8_numpy  # noqa: E402
from bitloom_packer.safetensors_io import (  # noqa: E402
    decode_fp8_e4m3_bytes,
    decode_safetensor_bytes,
    load_safetensor_raw_bytes,
    read_safetensors_header,
    write_safetensors_file,
)


def _write_raw_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> None:
    """Write a minimal safetensors file supporting arbitrary dtypes (including F8_E4M3)."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    payload_parts: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        payload_parts.append(raw)
        offset = end
    hdr_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_raw) % 8)) % 8
    hdr_raw += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_raw)))
        fh.write(hdr_raw)
        for part in payload_parts:
            fh.write(part)


def test_safetensors_fp8_e4m3_decoding_all_256_codes() -> None:
    all_bytes = bytes(range(256))
    decoded = decode_fp8_e4m3_bytes(all_bytes, (16, 16))
    decoded_via_dispatch = decode_safetensor_bytes(all_bytes, "F8_E4M3", (16, 16))
    assert decoded.dtype == np.float32
    assert decoded.shape == (16, 16)
    np.testing.assert_array_equal(
        decoded.view(np.uint32),
        decoded_via_dispatch.view(np.uint32),
    )

    expected_u16 = np.array([fp8_e4m3_u8_to_bf16_u16(b) for b in range(256)], dtype=np.uint16)
    expected_f32 = (
        (expected_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(16, 16)
    )
    np.testing.assert_array_equal(decoded.view(np.uint32), expected_f32.view(np.uint32))


def test_synthetic_smoke_cli_schema_and_invariants(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    out_md = tmp_path / "smoke.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "bench_qat_dflash2.py"),
            "--synthetic-smoke",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "BitLoom QAT 4-bit" in proc.stdout
    assert out_json.is_file()
    assert out_md.is_file()

    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    assert sanitizer.scan_text(json_text, "smoke.json") == []
    assert sanitizer.scan_text(md_text, "smoke.md") == []

    payload = json.loads(json_text)
    assert payload["schema_version"] == 1
    assert payload["mode"] == "synthetic_smoke"

    # DFlash2 compression invariants (Principle #2)
    assert len(payload["dflash_compression"]) == 1
    df = payload["dflash_compression"][0]
    bm = df["bitmap_bf16"]
    e7 = df["escape_int7_comparison"]
    assert bm["all_bit_exact"] is True
    assert bm["max_abs_err"] == 0.0
    assert bm["bit_exact_layers"] == df["linear_layer_count"] == 5
    assert 10.0 < bm["overall_bpw"] < 14.0
    assert bm["size_reduction_pct"] > 15.0
    assert e7["weighted_sqnr_db"] < 40.0
    assert e7["act_probe_m16_max_abs_err"] > 0.0
    assert e7["bitmap_bf16_act_probe_m16_max_abs_err"] == 0.0
    assert len(df["codebook_tensors"]) == 1
    assert df["codebook_tensors"][0]["k_group_128_bit_exact"] is True

    # NVFP4 / QAT MXFP4 invariants (Principle #1)
    fp4 = payload["fp4_analysis"]
    ce = fp4["codeword_entropy"]
    zdq = fp4["zero_double_quant_redline"]
    assert 3.0 < ce["canonical_15sym_entropy_bpw"] < ce["raw_16sym_entropy_bpw"] <= 4.0
    assert ce["nvfp4_entropy_floor_bpw"] < 4.5
    assert ce["ocp_mxfp4_entropy_floor_bpw"] < 4.25
    assert zdq["qat_mxfp4_transcode_nibble_mismatches"] == 0
    assert zdq["qat_mxfp4_transcode_bit_exact"] is True
    assert zdq["ocp_mxfp4_fake_qat_roundtrip_all_zero_ulp"] is True
    assert zdq["ocp_mxfp4_fake_qat_roundtrip_max_abs_err"] == 0.0

    by_method = {m["method"]: m for m in zdq["methods_vs_exact_nvfp4_ref"]}
    assert by_method["zero_loss_native_transcode (Principle #1)"]["sqnr_db"] == "inf"
    e7_dq = by_method["double_quant_escape_int7_esc6_t018 (FORBIDDEN)"]
    mx_dq = by_method["double_quant_ocp_mxfp4_g32_requant (FORBIDDEN cross-format)"]
    i4_dq = by_method["double_quant_rtn_int4_per_channel (FORBIDDEN)"]
    assert e7_dq["physical_bpw"] > 4.5
    assert float(i4_dq["sqnr_db"]) < float(mx_dq["sqnr_db"]) < float(e7_dq["sqnr_db"])


def test_file_loader_roundtrip_dflash_and_nvfp4_shards(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)

    # 1. Synthetic DFlash2 BF16 safetensors file
    dflash_dir = tmp_path / "mini-dflash2"
    dflash_dir.mkdir()
    (dflash_dir / "config.json").write_text(
        json.dumps({"architectures": ["DFlash2DraftModel"], "block_size": 16}),
        encoding="utf-8",
    )
    w1 = rng.normal(0.0, 0.02, size=(64, 256)).astype(np.float32)
    cb = rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float32)
    write_safetensors_file(
        dflash_dir / "model.safetensors",
        {
            "fc.weight": w1,
            "candidate_selector.predecessor_codebook": cb,
        },
        bf16_keys={"fc.weight", "candidate_selector.predecessor_codebook"},
    )
    df_summary, cached = bench.load_and_analyze_dflash_file(
        dflash_dir / "model.safetensors", label="mini-dflash2"
    )
    assert df_summary["linear_layer_count"] == 1
    assert df_summary["bitmap_bf16"]["all_bit_exact"] is True
    assert df_summary["source_ref"] == "<SMR_MODELS_ROOT>/mini-dflash2"
    assert "fc.weight" in cached
    assert len(df_summary["codebook_tensors"]) == 1

    # 2. Synthetic sharded NVFP4 MoE directory with 1 FP8-only shard + 1 expert shard
    fp4_dir = tmp_path / "mini-qwen4-nvfp4"
    fp4_dir.mkdir()
    shard1 = fp4_dir / "model-00001-of-00002.safetensors"
    shard2 = fp4_dir / "model-00002-of-00002.safetensors"

    fp8_emb = float32_to_fp8_e4m3_u8_numpy(rng.normal(0.0, 0.02, size=(32, 16)).astype(np.float32))
    _write_raw_safetensors(
        shard1,
        {"model.ngram_embedding.weight": ("F8_E4M3", (32, 16), fp8_emb.tobytes())},
    )

    expert_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weight_map: dict[str, str] = {"model.ngram_embedding.weight": shard1.name}
    for proj, (n, k) in (
        ("gate_proj", (64, 256)),
        ("up_proj", (64, 256)),
        ("down_proj", (256, 64)),
    ):
        base = f"model.language_model.layers.0.mlp.experts.0.{proj}"
        nibs = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
        packed = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
        sc_u8 = float32_to_fp8_e4m3_u8_numpy(
            rng.uniform(8.0, 128.0, size=(n, k // 16)).astype(np.float32)
        )
        sc2 = np.array(0.0003, dtype="<f4")
        expert_tensors[f"{base}.weight"] = ("U8", packed.shape, packed.tobytes())
        expert_tensors[f"{base}.weight_scale"] = ("F8_E4M3", sc_u8.shape, sc_u8.tobytes())
        expert_tensors[f"{base}.weight_scale_2"] = ("F32", (), sc2.tobytes())
        for suffix in (".weight", ".weight_scale", ".weight_scale_2"):
            weight_map[f"{base}{suffix}"] = shard2.name

    _write_raw_safetensors(shard2, expert_tensors)
    (fp4_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    _, entries2 = read_safetensors_header(shard2)
    raw_b = load_safetensor_raw_bytes(
        entries2["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]
    )
    assert len(raw_b) == 64 * 128

    fp4_res, rep_packed = bench.load_and_analyze_fp4_dir(fp4_dir, max_experts=2)
    assert fp4_res["sampled_expert_tensors"] == 3
    assert fp4_res["sampled_shards"] == [shard2.name]
    assert fp4_res["zero_double_quant_redline"]["qat_mxfp4_transcode_bit_exact"] is True
    assert set(rep_packed.keys()) == {"gate_proj", "up_proj", "down_proj"}
    assert sanitizer.scan_text(json.dumps(fp4_res), "fp4_res.json") == []
