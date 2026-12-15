"""W082 P0/P1 tests: SINQ numerical guards, early stop, Winsorized RMS, CLI & safetensors."""

from __future__ import annotations

import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from bitloom_packer.cli import build_parser, validate_cli_args
from bitloom_packer.cli import main as cli_main
from bitloom_packer.encoders.rd_waterfill import quantize_escape_rd_waterfill_numpy
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    discover_safetensors_shards,
    float32_to_bf16_u16,
    iter_safetensors_entries,
    load_safetensor_entry,
    load_safetensor_raw_bytes,
    read_safetensors_header,
    write_safetensors_file,
    write_sharded_safetensors,
)
from bitloom_packer.transforms.sinq import (
    SinqResult,
    absorb_sinq_into_prev_linear,
    absorb_sinq_into_rmsnorm,
    check_zero_centered_rmsnorm_bf16_absorption,
    compute_shared_col_scales,
    sinq_normalize,
)

# ---------------------------------------------------------------------------
# 1. P0 safetensors_io: stale index/shard cleanup, atomic staging & rollback
# ---------------------------------------------------------------------------


def test_repack_multishard_to_single_and_fewer_shards_cleans_stale_index(tmp_path: Path) -> None:
    rng = np.random.default_rng(8201)
    out_dir = tmp_path / "ckpt"

    # Pass 1: 4-shard checkpoint + model.safetensors.index.json
    arrays_v1 = {
        f"v1.layer.{i}.weight": rng.standard_normal((32, 64)).astype(np.float32) for i in range(4)
    }
    files_v1, idx_v1, _, _ = write_sharded_safetensors(
        out_dir,
        arrays_v1,
        bf16_keys=set(arrays_v1),
        max_shard_bytes=5_000,
    )
    assert idx_v1 == "model.safetensors.index.json"
    assert len(files_v1) == 4
    assert (out_dir / "model.safetensors.index.json").is_file()

    # Pass 2: Re-pack into 2 shards (fewer shards than Pass 1)
    arrays_v2 = {
        f"v2.layer.{i}.weight": (rng.standard_normal((32, 64)) * 2.0).astype(np.float32)
        for i in range(2)
    }
    files_v2, idx_v2, _, _ = write_sharded_safetensors(
        out_dir,
        arrays_v2,
        bf16_keys=set(arrays_v2),
        max_shard_bytes=5_000,
    )
    assert idx_v2 == "model.safetensors.index.json"
    assert len(files_v2) == 2
    for old_shard in files_v1:
        assert not (out_dir / old_shard).exists(), f"stale shard {old_shard} was not cleaned"
    loaded_v2 = {e.name: load_safetensor_entry(e) for e in iter_safetensors_entries(out_dir)}
    assert set(loaded_v2) == set(arrays_v2)

    # Pass 3: Re-pack same directory into a single file -> stale index & multi-shards MUST vanish
    arrays_v3 = {"v3.final.weight": np.full((16, 32), 3.25, dtype=np.float32)}
    files_v3, idx_v3, _, _ = write_sharded_safetensors(
        out_dir,
        arrays_v3,
        bf16_keys=set(arrays_v3),
        max_shard_bytes=1_000_000,
    )
    assert files_v3 == ["model.bitloom.safetensors"]
    assert idx_v3 is None
    assert not (out_dir / "model.safetensors.index.json").exists()
    for old_shard in files_v2:
        assert not (out_dir / old_shard).exists()

    shards_v3 = discover_safetensors_shards(out_dir)
    assert shards_v3 == [(out_dir / "model.bitloom.safetensors", None)]
    loaded_v3 = {e.name: load_safetensor_entry(e) for e in iter_safetensors_entries(out_dir)}
    assert set(loaded_v3) == {"v3.final.weight"}
    np.testing.assert_array_equal(loaded_v3["v3.final.weight"], arrays_v3["v3.final.weight"])

    # Pass 4: Single file -> Multi-shard also cleans stale single_file_name
    files_v4, idx_v4, _, _ = write_sharded_safetensors(
        out_dir,
        arrays_v1,
        bf16_keys=set(arrays_v1),
        max_shard_bytes=5_000,
    )
    assert idx_v4 == "model.safetensors.index.json"
    assert len(files_v4) == 4
    assert not (out_dir / "model.bitloom.safetensors").exists()
    loaded_v4 = {e.name: load_safetensor_entry(e) for e in iter_safetensors_entries(out_dir)}
    assert set(loaded_v4) == set(arrays_v1)


def test_fault_injection_mid_write_and_mid_commit_preserves_prior_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(8202)
    out_dir = tmp_path / "atomic_ckpt"
    good_arrays = {
        f"good.{i}.weight": rng.standard_normal((32, 64)).astype(np.float32) for i in range(3)
    }
    good_shards, good_idx, _, _ = write_sharded_safetensors(
        out_dir,
        good_arrays,
        bf16_keys=set(good_arrays),
        max_shard_bytes=5_000,
    )
    assert good_idx == "model.safetensors.index.json"
    assert len(good_shards) == 3
    snapshot_bytes = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir()) if p.is_file()}

    # 1. While staging shards before finalize(), discover_safetensors_shards must NOT see temp files
    writer_live = ShardedSafetensorsWriter(out_dir, max_shard_bytes=5_000)
    writer_live.add_arrays({"staging.0": np.ones((32, 64), dtype=np.float32)})
    writer_live.flush_shard()
    discovered_during_stage = [p.name for p, _ in discover_safetensors_shards(out_dir)]
    assert discovered_during_stage == sorted(good_shards)
    writer_live.cleanup()

    # 2. Fault injected on the 2nd shard write inside flush_shard()
    real_write = write_safetensors_file
    call_count = 0

    def _boom_on_second_shard(path: Path, *args, **kwargs) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("simulated disk full during shard 2 write")
        real_write(path, *args, **kwargs)

    monkeypatch.setattr(
        "bitloom_packer.safetensors_io.write_safetensors_file", _boom_on_second_shard
    )
    bad_arrays = {
        f"bad.{i}.weight": np.full((32, 64), float(i), dtype=np.float32) for i in range(3)
    }
    with pytest.raises(OSError, match="simulated disk full"):
        write_sharded_safetensors(out_dir, bad_arrays, max_shard_bytes=5_000)
    monkeypatch.undo()

    after_write_fail = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())}
    assert after_write_fail == snapshot_bytes

    # 3. Fault injected mid-finalize() AFTER shard 1 has already replaced good shard 1!
    replace_calls = 0
    orig_commit_replace = ShardedSafetensorsWriter._commit_replace

    def _boom_mid_commit(self: ShardedSafetensorsWriter, src: Path, dst: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("simulated power/IO failure mid-commit after shard 1 replaced")
        orig_commit_replace(self, src, dst)

    monkeypatch.setattr(ShardedSafetensorsWriter, "_commit_replace", _boom_mid_commit)
    with pytest.raises(OSError, match="mid-commit"):
        write_sharded_safetensors(out_dir, bad_arrays, max_shard_bytes=5_000)
    monkeypatch.undo()

    after_commit_fail = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())}
    assert after_commit_fail == snapshot_bytes
    loaded = {e.name: load_safetensor_entry(e) for e in iter_safetensors_entries(out_dir)}
    assert set(loaded) == set(good_arrays)


def test_index_missing_shard_or_missing_tensor_raises_immediately(tmp_path: Path) -> None:
    shard_dir = tmp_path / "broken_ckpt"
    write_safetensors_file(
        shard_dir / "model-00001-of-00002.safetensors",
        {"layer.0.weight": np.ones((8, 8), dtype=np.float32)},
    )

    # Case A: index references missing shard file -> FileNotFoundError
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 512},
                "weight_map": {
                    "layer.0.weight": "model-00001-of-00002.safetensors",
                    "layer.1.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002.safetensors"):
        list(iter_safetensors_entries(shard_dir))

    # Case B: shard exists, but tensor declared in index weight_map is absent -> KeyError
    write_safetensors_file(
        shard_dir / "model-00002-of-00002.safetensors",
        {"unrelated.weight": np.zeros((8, 8), dtype=np.float32)},
    )
    with pytest.raises(KeyError, match="layer.1.weight"):
        list(iter_safetensors_entries(shard_dir))

    # Case C: truncated payload raises ValueError on header/raw read
    trunc_path = tmp_path / "truncated.safetensors"
    write_safetensors_file(trunc_path, {"w": np.arange(64, dtype=np.float32)})
    raw_full = trunc_path.read_bytes()
    trunc_path.write_bytes(raw_full[:-16])
    with pytest.raises(ValueError, match="invalid data_offsets"):
        read_safetensors_header(trunc_path)

    fake_entry = SafetensorEntry(
        name="w",
        dtype="F32",
        shape=(64,),
        data_offsets=(0, 256),
        shard_path=trunc_path,
        data_start=len(raw_full) - 256,
    )
    with pytest.raises(ValueError, match="truncated safetensors payload"):
        load_safetensor_raw_bytes(fake_entry)


def test_resident_vs_payload_bytes_chunked_bf16_and_ondemand_gc(tmp_path: Path) -> None:
    out_dir = tmp_path / "res_vs_pay"
    arr0 = np.linspace(-1.5, 1.5, 1024, dtype=np.float32).reshape(32, 32)
    arr1 = np.linspace(-2.0, 2.0, 1024, dtype=np.float32).reshape(32, 32)

    # payload = 2048 B each (BF16), resident = 4096 B each (FP32).
    # With max_shard_bytes=6000 (default max_resident_bytes=6000), two arrays (8192 B resident)
    # flush early based on resident RAM even though payload (4096 B) < 6000!
    writer = ShardedSafetensorsWriter(
        out_dir,
        max_shard_bytes=6_000,
        gc_threshold_bytes=8_000,
    )
    writer.add_arrays({"t0": arr0}, bf16_keys={"t0"})
    assert writer.payload_bytes == 2_048
    assert writer.resident_bytes == 4_096
    assert writer.gc_collect_count == 0

    writer.add_arrays({"t1": arr1}, bf16_keys={"t1"})
    # First tensor flushed (4096 B released < 8000 B threshold -> 0 GC runs so far)
    assert writer.gc_collect_count == 0
    assert writer.payload_bytes == 2_048
    assert writer.resident_bytes == 4_096

    shards, idx_name, total_payload, _ = writer.finalize()
    # Second flush released another 4096 B (cumulative 8192 >= 8000) -> exactly 1 GC run!
    assert writer.gc_collect_count == 1
    assert len(shards) == 2
    assert idx_name == "model.safetensors.index.json"
    assert total_payload == 4_096

    # Non-contiguous transposed/sliced FP32 -> BF16 chunked write produces bit-exact BF16
    # without allocating a full-tensor BF16 buffer.
    big_base = np.linspace(-3.0, 3.0, 5 * 1024 * 1024, dtype=np.float32).reshape(2560, 2048)
    noncontig_view = big_base[:, ::2]  # 2560 x 1024 non-contiguous (~10 MiB FP32)
    tiny_slice = big_base[:4, :8]  # tiny view into 20 MiB parent -> detached on buffer

    det_writer = ShardedSafetensorsWriter(tmp_path / "detach_check", max_shard_bytes=50_000_000)
    det_writer.add_arrays({"tiny": tiny_slice}, bf16_keys={"tiny"})
    assert det_writer._buf_arrays["tiny"].base is None
    det_writer.cleanup()

    st_chunked = tmp_path / "chunked_bf16.safetensors"
    tracemalloc.start()
    try:
        write_safetensors_file(
            st_chunked,
            {"noncontig": noncontig_view},
            bf16_keys={"noncontig"},
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Unchunked full BF16 + F32 + uint32 RNE temporaries on 2.62M elems took ~39.3 MiB;
    # 512K-elem streaming chunking bounds peak allocations to < 12 MiB and matches bit-for-bit.
    assert peak_bytes < 12 * 1024 * 1024
    entries = list(iter_safetensors_entries(st_chunked))
    assert len(entries) == 1 and entries[0].dtype == "BF16"
    got_u16 = float32_to_bf16_u16(load_safetensor_entry(entries[0]))
    ref_u16 = float32_to_bf16_u16(noncontig_view)
    np.testing.assert_array_equal(got_u16, ref_u16)


# ---------------------------------------------------------------------------
# 2. P0 CLI parameter guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-super-experts", "-1"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-super-experts", "5"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-super-experts", "99"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "0.0"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "-0.1"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "0.5"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "1.0"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "nan"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--escape-target", "inf"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-shard-size-gb", "-0.5"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-shard-size-gb", "nan"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--max-shard-size-gb", "inf"],
        ["pack-gold", "in.safetensors", "--output-dir", "out", "--min-dim", "0"],
        ["pack-gold", "same_dir", "--output-dir", "same_dir"],
        ["pack", "in.safetensors", "--output-dir", "out", "--escape-target", "-0.05"],
        ["pack", "in.safetensors", "--output-dir", "out", "--escape-target", "0.75"],
        ["pack", "in.safetensors", "--output-dir", "out", "--limit", "-2"],
        ["simulate", "--escape-target", "0.0"],
        ["simulate", "--escape-target", "0.6"],
        ["simulate", "--shape", "0x128"],
        ["inspect", "in.npy", "--escape-targets", "0.15,0.60"],
        ["inspect", "in.npy", "--min-dim", "-4"],
    ],
)
def test_cli_rejects_invalid_boundary_arguments(bad_argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(bad_argv)
    assert exc_info.value.code == 2


def test_cli_accepts_valid_boundary_arguments() -> None:
    parser = build_parser()
    for m in (0, 1, 4):
        args = parser.parse_args(
            [
                "pack-gold",
                "src_model",
                "--output-dir",
                "dst_model",
                "--max-super-experts",
                str(m),
                "--escape-target",
                "0.18",
                "--max-shard-size-gb",
                "0.0",
            ]
        )
        validate_cli_args(args)
        assert args.max_super_experts == m
        assert args.max_shard_size_gb == 0.0


# ---------------------------------------------------------------------------
# 3. P1 SINQ numerical guards, BF16 zero-centered RMSNorm, early stop & Winsorized RMS
# ---------------------------------------------------------------------------


def test_sinq_rejects_nan_inf_empty_and_invalid_eps() -> None:
    w_nan = np.ones((16, 16), dtype=np.float32)
    w_nan[3, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sinq_normalize(w_nan)

    w_inf = np.ones((16, 16), dtype=np.float32)
    w_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        sinq_normalize(w_inf)

    with pytest.raises(ValueError, match="non-empty"):
        sinq_normalize(np.empty((0, 16), dtype=np.float32))

    w_ok = np.ones((8, 16), dtype=np.float32)
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            sinq_normalize(w_ok, eps=bad_eps)

    with pytest.raises(ValueError, match="finite"):
        compute_shared_col_scales([w_ok, w_nan])

    with pytest.raises(ValueError, match="finite"):
        absorb_sinq_into_rmsnorm(np.array([1.0, np.nan], dtype=np.float32), np.ones(2))

    with pytest.raises(ValueError, match="finite"):
        absorb_sinq_into_prev_linear(
            np.ones((2, 4), dtype=np.float32),
            None,
            np.array([1.0, np.inf], dtype=np.float32),
        )


def test_sinq_near_constant_large_mean_channel_and_gauge_recentering() -> None:
    rng = np.random.default_rng(8203)
    w = rng.laplace(scale=0.5, size=(32, 64)).astype(np.float32)
    # Pathological near-constant row: std ~= 2e-6 > eps=1e-6, RMS ~= 1.0.
    # Without relative s_min = max(eps, rel_eps * rms), dividing by 2e-6 blows weights to 500,000!
    w[0, :] = np.tile(np.array([1.0, 1.000004], dtype=np.float32), 32)

    res = sinq_normalize(w, num_iters=8, eps=1e-6, rel_eps=1e-2)
    assert np.all(np.isfinite(res.normalized))
    assert float(np.max(np.abs(res.normalized))) < 250.0  # bounded by ~1/rel_eps=100, NOT 500,000!
    np.testing.assert_allclose(res.reconstruct(), w, rtol=1e-4, atol=1e-5)

    # Extreme large & small matrices trigger automatic gauge re-centering D_r'=a*D_r, D_c'=D_c/a
    base = (
        rng.laplace(scale=0.5, size=(32, 64))
        * rng.lognormal(0.0, 0.4, size=(32, 1))
        * rng.lognormal(0.0, 0.4, size=(1, 64))
    ).astype(np.float32)

    w_huge = (base.astype(np.float64) * 1e20).astype(np.float32)
    res_huge = sinq_normalize(w_huge, num_iters=8)
    assert np.all(np.isfinite(res_huge.row_scales)) and np.all(np.isfinite(res_huge.col_scales))
    assert float(np.max(res_huge.row_scales)) < 1e13
    assert float(np.max(res_huge.col_scales)) < 1e13
    np.testing.assert_allclose(res_huge.reconstruct(), w_huge, rtol=1e-4, atol=1e-10)

    w_tiny = (base.astype(np.float64) * 1e-20).astype(np.float32)
    res_tiny = sinq_normalize(w_tiny, num_iters=8, eps=1e-30)
    assert np.all(res_tiny.row_scales > 0.0) and np.all(res_tiny.col_scales > 0.0)
    assert float(np.min(res_tiny.row_scales)) > 1e-13
    assert float(np.min(res_tiny.col_scales)) > 1e-13
    np.testing.assert_allclose(res_tiny.reconstruct(), w_tiny, rtol=1e-4, atol=1e-30)

    # Explicit recenter_scales=True equalizes geometric means of row_scales and col_scales
    res_rc = sinq_normalize(base * 0.02, num_iters=8, recenter_scales=True)
    assert math.isclose(
        float(np.mean(np.log(res_rc.row_scales))),
        float(np.mean(np.log(res_rc.col_scales))),
        rel_tol=1e-4,
        abs_tol=1e-5,
    )
    np.testing.assert_allclose(res_rc.reconstruct(), base * 0.02, rtol=1e-4, atol=1e-5)

    # Legacy 6-argument SinqResult construction remains 100% compatible
    legacy = SinqResult(
        normalized=res.normalized,
        row_scales=res.row_scales,
        col_scales=res.col_scales,
        imbalance_before=res.imbalance_before,
        imbalance_after=res.imbalance_after,
        iterations=8,
    )
    assert legacy.actual_iters == 8


def test_zero_centered_rmsnorm_bf16_absorption_detects_zero_collapse_and_rel_err() -> None:
    # Channel 0: nw=0, cs=0.001 -> (1+0)*0.001 - 1 = -0.999 -> BF16=-1.0 -> gain=0.0 (100% dead!)
    # Channel 1: nw=0, cs=0.01  -> -0.99 -> BF16=-0.98828125 -> gain=0.01171875 (~17.2% error)
    # Channel 2: nw=0, cs=-0.02 -> -1.02 -> BF16=-1.015625 (negative gain preserved, small err)
    # Channel 3: nw=0.1, cs=0.9 -> -0.01 -> BF16=-0.00994873 -> gain=0.990051 (0.005% error, safe)
    nw = np.array([0.0, 0.0, 0.0, 0.1], dtype=np.float32)
    cs = np.array([0.001, 0.01, -0.02, 0.9], dtype=np.float32)

    rep = check_zero_centered_rmsnorm_bf16_absorption(nw, cs, max_rel_err=0.05)
    assert rep.is_safe is False
    assert rep.num_zeroed == 1
    assert rep.effective_gain_bf16[0] == 0.0
    assert math.isclose(float(rep.rel_error[0]), 1.0, rel_tol=1e-6)
    assert rep.rel_error[1] > 0.15
    assert 0 in rep.unsafe_indices and 1 in rep.unsafe_indices
    assert 3 not in rep.unsafe_indices
    assert "input_scale" in rep.recommendation

    # Default validate_bf16=False preserves backward-compatible ndarray return
    out_unchecked = absorb_sinq_into_rmsnorm(nw, cs, zero_centered=True)
    assert isinstance(out_unchecked, np.ndarray) and out_unchecked.dtype == np.float32

    # validate_bf16=True intercepts channel death / large BF16 relative error
    with pytest.raises(ValueError, match="zeroed=1"):
        absorb_sinq_into_rmsnorm(nw, cs, zero_centered=True, validate_bf16=True)

    # Healthy column scales pass validation cleanly
    nw_safe = np.zeros(16, dtype=np.float32)
    cs_safe = np.linspace(0.6, 1.6, 16, dtype=np.float32)
    rep_safe = check_zero_centered_rmsnorm_bf16_absorption(nw_safe, cs_safe, max_rel_err=0.05)
    assert rep_safe.is_safe is True
    assert rep_safe.num_zeroed == 0 and rep_safe.num_sign_flipped == 0
    out_safe = absorb_sinq_into_rmsnorm(nw_safe, cs_safe, zero_centered=True, validate_bf16=True)
    np.testing.assert_allclose(1.0 + out_safe, cs_safe, rtol=1e-6, atol=1e-6)


def test_sinq_early_stopping_and_shared_sinq_memory_reduction() -> None:
    rng = np.random.default_rng(8204)
    base = rng.laplace(scale=0.03, size=(128, 512)).astype(np.float32)
    w = (
        base
        * rng.lognormal(0.0, 0.45, size=(128, 1)).astype(np.float32)
        * rng.lognormal(0.0, 0.45, size=(1, 512)).astype(np.float32)
    )

    # Regression mode tol=0.0 runs full 8 iterations
    res_full = sinq_normalize(w, num_iters=8, tol=0.0)
    assert res_full.iterations == 8 and res_full.actual_iters == 8

    # Early stopping stops in < 8 iterations (>= min_iters=2) with consistent reconstruction & SQNR
    res_early = sinq_normalize(w, num_iters=8, tol=1e-2, min_iters=2)
    assert res_early.iterations == 8
    assert res_early.actual_iters is not None
    assert 2 <= res_early.actual_iters < 8
    np.testing.assert_allclose(res_early.reconstruct(), w, rtol=1e-4, atol=1e-6)

    q_full, s_full = quantize_escape_rd_waterfill_numpy(
        w, res_full.col_scales, logical_bits=7, escape_target=0.18, escape_value_bits=6
    )
    q_early, s_early = quantize_escape_rd_waterfill_numpy(
        w, res_early.col_scales, logical_bits=7, escape_target=0.18, escape_value_bits=6
    )
    rec_full = (q_full.astype(np.float32) * s_full[:, None]) * res_full.col_scales[None, :]
    rec_early = (q_early.astype(np.float32) * s_early[:, None]) * res_early.col_scales[None, :]
    mse_full = float(np.mean((w - rec_full) ** 2))
    mse_early = float(np.mean((w - rec_early) ** 2))
    sqnr_diff_db = abs(10.0 * math.log10(mse_early / mse_full))
    assert sqnr_diff_db < 0.05

    # Already-normalized matrix stops at min_iters=2 (requires 2 consecutive converged rounds)
    res_already = sinq_normalize(res_full.normalized, num_iters=8, tol=1e-2, min_iters=2)
    assert res_already.actual_iters == 2

    # Shared SINQ equivalence vs vstack & >= 50% peak temporary allocation reduction
    w_gate = (
        rng.laplace(scale=0.02, size=(512, 1024)) * rng.lognormal(0.0, 0.35, size=(1, 1024))
    ).astype(np.float32)
    w_up = (
        rng.laplace(scale=0.025, size=(512, 1024)) * rng.lognormal(0.0, 0.35, size=(1, 1024))
    ).astype(np.float32)

    for mode in ("std", "rms", "winsorized_rms"):
        ref_joint = sinq_normalize(
            np.vstack([w_gate, w_up]),
            num_iters=6,
            scale_mode=mode,
            winsor_lambda=3.0,
        )
        shared_cs, layers = compute_shared_col_scales(
            [w_gate, w_up],
            num_iters=6,
            scale_mode=mode,
            winsor_lambda=3.0,
        )
        np.testing.assert_allclose(shared_cs, ref_joint.col_scales, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[0][0], ref_joint.normalized[:512], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[1][0], ref_joint.normalized[512:], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[0][1], ref_joint.row_scales[:512], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[1][1], ref_joint.row_scales[512:], rtol=1e-5, atol=1e-5)

    input_bytes = w_gate.nbytes + w_up.nbytes  # 4 MiB total
    tracemalloc.start()
    try:
        _ = compute_shared_col_scales([w_gate, w_up], num_iters=8)
        _, peak_alloc = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Old implementation allocated vstack (1x) + cur copy (1x) + slice copies (1x) + std temp (1x)
    # >= 4.0x input_bytes; block-streaming allocates 1x working copy + 0.5x per-submatrix temp.
    assert peak_alloc < int(input_bytes * 1.85)


def test_winsorized_rms_never_clips_weights_and_resists_outliers() -> None:
    rng = np.random.default_rng(8205)
    w = rng.standard_normal((256, 512)).astype(np.float32)
    # Inject sparse heavy outliers across row 0 (escaped cleanly by esc6 +-120 LUT)
    w[0, :8] = 48.0

    res_std = sinq_normalize(w, num_iters=8, scale_mode="std")
    res_win = sinq_normalize(w, num_iters=8, scale_mode="winsorized_rms", winsor_lambda=2.5)

    # Exact weight preservation (zero weight clipping!)
    np.testing.assert_allclose(res_win.reconstruct(), w, rtol=1e-4, atol=1e-4)

    # Main-body elements of row 0 retain higher resolution under Winsorized RMS than under STD
    body_rms_std = float(np.sqrt(np.mean(res_std.normalized[0, 8:] ** 2)))
    body_rms_win = float(np.sqrt(np.mean(res_win.normalized[0, 8:] ** 2)))
    assert body_rms_win > body_rms_std * 1.15
