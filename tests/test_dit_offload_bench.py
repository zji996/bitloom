"""Pure-CPU unit tests for multi-layer DiT Single-Arena packing & offload benchmark harness.

Runs in the CPU-only workspace ``.venv`` without importing ``torch``, verifying:
1. 128B-aligned multi-layer ``BitmapFp8BlockArena`` NumPy pack/unpack round-trip & 0-ULP FP8 parity.
2. ``scripts/bench_dit_offload.py --synthetic-smoke`` CLI execution, JSON/Markdown schema,
   AdaLN 0-ULP ``bitmap_bf16`` & high-SQNR ``bitmap_fp8`` audit, and zero sanitization violations.
3. Optional PyTorch ``BitmapFp8BlockArena`` + ``BitmapFp8DoubleBufferPrefetcher`` parity when
   ``torch`` is available.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import check_sanitization as sanitizer  # noqa: E402
from bitloom_kernels.bitmap_fp8 import (  # noqa: E402
    pack_bitmap_fp8_block_arena_numpy,
    unpack_bitmap_fp8_block_arena_numpy,
)
from bitloom_packer.encoders.bitmap_fp8 import (  # noqa: E402
    pack_bitmap_fp8_numpy,
    unpack_bitmap_fp8_codes_numpy,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_SKIP_NO_TORCH = (
    pytest.mark.skipif(not _HAS_TORCH, reason="Requires PyTorch")
    if pytest is not None
    else (lambda fn: fn)
)


def _assert_raises_value_error(fn, substr: str) -> None:
    if pytest is not None:
        with pytest.raises(ValueError, match=substr):
            fn()
    else:
        try:
            fn()
        except ValueError as exc:
            assert substr in str(exc), f"Expected {substr!r} in {exc!r}"
        else:
            raise AssertionError(f"Expected ValueError matching {substr!r}")


def test_numpy_block_arena_roundtrip_and_128b_alignment() -> None:
    if not _HAS_TORCH:
        assert "torch" not in sys.modules

    rng = np.random.default_rng(20261212)
    shapes = [
        ("attn.to_q", (32, 256)),
        ("attn.to_k", (32, 352)),  # non-256-aligned K
        ("attn.to_v", (16, 256)),
        ("attn.to_out.0", (24, 256)),
        ("ff.net.0.proj", (64, 256)),
        ("ff.net.2", (16, 128)),
    ]

    packs = {}
    orig_codes = {}
    for idx, (name, shp) in enumerate(shapes):
        if idx == 2:
            # Zero-escape edge case (only 2 exponents present)
            u8 = np.full(shp, np.uint8((7 << 3) | 3), dtype=np.uint8)
            u8[:, 1::2] = np.uint8((6 << 3) | 5)
            pack = pack_bitmap_fp8_numpy(u8, k_group=256, per_row_dict=True)
            assert pack.num_escapes == 0
        else:
            w = (rng.standard_normal(shp) * 0.03).astype(np.float32)
            pack = pack_bitmap_fp8_numpy(w, k_group=256, per_row_dict=True)
        packs[name] = pack
        codes, _ = unpack_bitmap_fp8_codes_numpy(pack)
        orig_codes[name] = codes

    arena, meta = pack_bitmap_fp8_block_arena_numpy(packs, align=128)
    assert arena.ndim == 1
    assert arena.dtype == np.uint8
    assert arena.size == meta["total_arena_bytes"]
    assert arena.size % 128 == 0
    assert meta["num_layers"] == len(shapes)

    # Every layer offset and every plane offset within each layer must be 128B aligned
    for entry in meta["layers"]:
        assert entry["offset"] % 128 == 0
        assert entry["nbytes"] % 128 == 0
        for s_info in entry["layer_meta"]["slices"].values():
            assert s_info["offset"] % 128 == 0

    restored = unpack_bitmap_fp8_block_arena_numpy(arena, meta)
    assert list(restored.keys()) == [name for name, _ in shapes]
    for name, orig_pack in packs.items():
        assert restored[name] == orig_pack
        rt_codes, _ = unpack_bitmap_fp8_codes_numpy(restored[name])
        assert np.array_equal(rt_codes, orig_codes[name])

    # Validation checks
    _assert_raises_value_error(
        lambda: pack_bitmap_fp8_block_arena_numpy(packs, align=96), "power of two"
    )
    _assert_raises_value_error(lambda: pack_bitmap_fp8_block_arena_numpy({}), "at least one layer")
    _assert_raises_value_error(
        lambda: unpack_bitmap_fp8_block_arena_numpy(arena[:-1], meta), "arena size"
    )


def test_dit_offload_synthetic_smoke_cli_and_sanitization(tmp_path: Path) -> None:
    out_json = tmp_path / "dit_smoke.json"
    out_md = tmp_path / "dit_smoke.md"

    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "bench_dit_offload.py"),
            "--synthetic-smoke",
            "--num-blocks",
            "4",
            "--seq-lens",
            "1024,2048",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert out_json.is_file()
    assert out_md.is_file()

    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    assert sanitizer.scan_text(json_text, "dit_smoke.json") == []
    assert sanitizer.scan_text(md_text, "dit_smoke.md") == []

    payload = json.loads(json_text)
    assert payload["schema_version"] == 1
    assert payload["mode"] == "synthetic_smoke"
    assert payload["meta"]["weights_source"] == "<SYNTHETIC_SMOKE>"

    b0 = payload["dit_block0_compression"]
    assert b0["num_layers"] == 6
    assert b0["arena_align_bytes"] == 128
    assert b0["arena_bytes"] % 128 == 0
    assert b0["arena_roundtrip_bit_exact"] is True
    assert b0["all_raw_fp8_0ulp_exact"] is True
    assert 6.8 <= b0["arena_bpw"] <= 7.9
    for row in b0["layers"]:
        assert row["raw_fp8_0ulp_exact"] is True
        assert row["raw_fp8_mismatches"] == 0
        assert row["g128_sqnr_db"] >= 31.0

    adaln = payload["adaln_compression"]
    assert adaln["bitmap_bf16"]["exact_0ulp"] is True
    assert adaln["bitmap_fp8"]["sqnr_db"] >= 31.0

    offload = payload["offload_benchmarks"]
    assert [entry["seq_len"] for entry in offload] == [1024, 2048]
    expected_strategies = {
        "baseline_a_naive_bf16_per_tensor",
        "baseline_b1_naive_fp8_unpacked",
        "baseline_b2_naive_bitmap_fp8_per_tensor",
        "bitloom_single_arena_sync",
        "bitloom_single_arena_double_buffer_async",
    }
    for entry in offload:
        assert set(entry["strategies"].keys()) == expected_strategies
        assert entry["strategies"]["bitloom_single_arena_sync"]["h2d_copies_per_block"] == 1
        assert (
            entry["strategies"]["bitloom_single_arena_double_buffer_async"]["h2d_copies_per_block"]
            == 1
        )
        assert (
            entry["strategies"]["bitloom_single_arena_double_buffer_async"][
                "async_equals_sync_exact"
            ]
            is True
        )


@_SKIP_NO_TORCH
def test_torch_block_arena_and_double_buffer_prefetcher() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import (  # noqa: PLC0415
        BitmapFp8BlockArena,
        BitmapFp8DoubleBufferPrefetcher,
        BitmapFp8GpuWeight,
        pack_bitmap_fp8_block_arena,
        unpack_bitmap_fp8_from_gpu,
    )

    rng = np.random.default_rng(77)
    packs = {
        "attn.to_q": pack_bitmap_fp8_numpy(
            (rng.standard_normal((16, 256)) * 0.03).astype(np.float32),
            k_group=256,
            per_row_dict=True,
        ),
        "ff.net.2": pack_bitmap_fp8_numpy(
            (rng.standard_normal((16, 352)) * 0.03).astype(np.float32),
            k_group=256,
            per_row_dict=True,
        ),
    }

    # Byte-for-byte identity between NumPy and PyTorch block arena packers
    arena_np, meta_np = pack_bitmap_fp8_block_arena_numpy(packs, align=128)
    gpu_weights_cpu = {k: BitmapFp8GpuWeight.from_pack(p, device="cpu") for k, p in packs.items()}
    blk_arena = pack_bitmap_fp8_block_arena(gpu_weights_cpu, align=128, pin_memory=False)
    assert np.array_equal(arena_np, blk_arena.arena.numpy())
    assert blk_arena.meta["total_arena_bytes"] == meta_np["total_arena_bytes"]

    # Zero-copy interop from NumPy buffer -> BitmapFp8BlockArena
    interop = BitmapFp8BlockArena.from_flat_arena(torch.from_numpy(arena_np.copy()), meta_np)
    views = interop.unpack_views()
    for name, orig_w in gpu_weights_cpu.items():
        assert torch.equal(
            unpack_bitmap_fp8_from_gpu(views[name], as_u8=True),
            unpack_bitmap_fp8_from_gpu(orig_w, as_u8=True),
        )

    # Double-buffer prefetcher streaming lifecycle (CPU path; GPU tested on real hardware)
    prefetcher = BitmapFp8DoubleBufferPrefetcher(blk_arena.nbytes, device="cpu", num_slots=2)
    assert prefetcher.staging_vram_bytes == blk_arena.nbytes * 2
    seen = 0
    for idx, staged_views in prefetcher.stream_blocks([blk_arena, interop, blk_arena]):
        assert idx == seen
        assert set(staged_views.keys()) == {"attn.to_q", "ff.net.2"}
        seen += 1
    assert seen == 3

    # When SM>=80 CUDA GPU is available, also verify async double-buffer vs sync bit-exact GEMM
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        from bitloom_kernels.ops import (  # noqa: PLC0415
            bitmap_fp8_gemm,
            ensure_bitmap_fp8_ops_registered,
        )

        ensure_bitmap_fp8_ops_registered()
        dev = torch.device("cuda:0")
        pinned_blocks = [
            blk_arena.pin_memory(),
            interop.pin_memory(),
            blk_arena.pin_memory(),
            interop.pin_memory(),
        ]
        max_b = max(b.nbytes for b in pinned_blocks)
        staging_sync = torch.empty((max_b,), dtype=torch.uint8, device=dev)
        gpu_prefetcher = BitmapFp8DoubleBufferPrefetcher(max_b, device=dev, num_slots=2)
        x_q = torch.randn((16, 256), device=dev, dtype=torch.bfloat16)
        x_f = torch.randn((16, 352), device=dev, dtype=torch.bfloat16)

        y_sync = None
        for b in pinned_blocks:
            v = b.copy_into(staging_sync, non_blocking=True)
            out = bitmap_fp8_gemm(x_q, v["attn.to_q"]) + bitmap_fp8_gemm(x_f, v["ff.net.2"])
            y_sync = out if y_sync is None else (y_sync + out)
        torch.cuda.synchronize(dev)

        # Two consecutive passes without reset() verify cross-pass event chaining
        for _pass in range(2):
            y_async = None
            for _idx, v in gpu_prefetcher.stream_blocks(pinned_blocks):
                out = bitmap_fp8_gemm(x_q, v["attn.to_q"]) + bitmap_fp8_gemm(x_f, v["ff.net.2"])
                y_async = out if y_async is None else (y_async + out)
        torch.cuda.synchronize(dev)
        assert y_sync is not None and y_async is not None
        assert torch.equal(y_sync, y_async)


if __name__ == "__main__":
    import tempfile

    test_numpy_block_arena_roundtrip_and_128b_alignment()
    with tempfile.TemporaryDirectory() as _td:
        test_dit_offload_synthetic_smoke_cli_and_sanitization(Path(_td))
    if _HAS_TORCH:
        test_torch_block_arena_and_double_buffer_prefetcher()
        print("ALL DIT OFFLOAD CPU + TORCH/CUDA TESTS PASSED!")
    else:
        print("ALL DIT OFFLOAD CPU TESTS PASSED (PyTorch not installed).")
