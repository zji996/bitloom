"""Pure-CPU tests for multi-SM fatbin precompilation, prebuilt `.so` loading,
11-file `vllm-bitloom` overlay verification, Dockerfile, and Compose templates.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

for _extra_dir in (_REPO_ROOT / "scripts", _REPO_ROOT / "docker"):
    _s = str(_extra_dir)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import apply_vllm_bitloom_overlay as overlay  # noqa: E402
import bitloom_kernels.afp8 as afp8_mod  # noqa: E402
import bitloom_kernels.bitmap_bf16_cuda as bitmap_bf16_mod  # noqa: E402
import bitloom_kernels.bitmap_fp8 as bitmap_fp8_mod  # noqa: E402
import bitloom_kernels.jit as jit_mod  # noqa: E402
import bitloom_kernels.lut4_silver as lut4_silver_mod  # noqa: E402
import bitloom_kernels.lut5_sel as lut5_sel_mod  # noqa: E402
import bitloom_kernels.qat_mxfp4_cuda as qat_mxfp4_mod  # noqa: E402
import build_fatbin_cache as fatbin_builder  # noqa: E402
import check_sanitization as sanitizer  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Kernel extension registry & prebuilt `.so` discovery (Open-Core runtime)
# ---------------------------------------------------------------------------


def test_all_five_kernel_extension_specs_have_csrc_files() -> None:
    names = [spec.name for spec in jit_mod.KERNEL_EXTENSION_SPECS]
    assert names == [
        "escape_int6",
        "bitmap_bf16",
        "bitmap_fp8",
        "afp8_prefill",
        "qat_mxfp4",
        "lut5_sel",
        "lut4_silver",
    ]
    csrc_available = jit_mod.csrc_root_dir().is_dir()
    for spec in jit_mod.KERNEL_EXTENSION_SPECS:
        src_dir = jit_mod.csrc_dir_for(spec.csrc_subdir)
        if csrc_available:
            for fname in spec.required_files:
                assert (src_dir / fname).is_file(), f"Missing {fname} for {spec.name}"
        else:
            # Open-Core stripped checkout: proprietary `csrc/` is intentionally absent.
            assert not src_dir.exists(), f"Unexpected partial csrc dir in stripped tree: {src_dir}"
        assert spec.op_names

    with pytest.raises(KeyError, match="Unknown BitLoom kernel extension"):
        jit_mod.get_kernel_extension_spec("nonexistent_kernel")


def test_find_prebuilt_so_manifest_sm_abi_and_staleness(tmp_path: Path) -> None:
    prebuilt_dir = tmp_path / "prebuilt"
    ext_name = "bitloom_escape_int6_sm_80_86_89_90_120_a1b2c3d4e5f6"
    so_rel = f"{ext_name}/{ext_name}.so"
    so_file = prebuilt_dir / so_rel
    so_file.parent.mkdir(parents=True)
    so_file.write_bytes(b"\x7fELF-fake-fatbin")

    src_dir = tmp_path / "csrc" / "escape_int6"
    src_dir.mkdir(parents=True)
    (src_dir / "bindings.cpp").write_text("// bindings\n", encoding="utf-8")
    (src_dir / "escape_int6_cuda.cu").write_text("// kernel v1\n", encoding="utf-8")
    src_sha = jit_mod._compute_source_content_sha256(src_dir)
    assert src_sha is not None

    manifest = {
        "schema_version": 1,
        "archs": ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
        "torch_version": "2.14.0+cu130",
        "cuda_version": "13.0",
        "extensions": {
            "escape_int6": {
                "so_relpath": so_rel,
                "source_sha256": src_sha,
                "archs": ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
                "torch_version": "2.14.0+cu130",
                "cuda_version": "13.0",
            }
        },
    }
    (prebuilt_dir / jit_mod.MANIFEST_FILENAME).write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    # Matches covered SM (sm_86 and sm_120) and compatible torch/cuda minor+major.
    with mock.patch.dict(
        os.environ, {jit_mod.PREBUILT_KERNELS_ENV: str(prebuilt_dir)}, clear=False
    ):
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_86",
                source_dir=src_dir,
                torch_version="2.14.1+cu132",
                cuda_version="13.2",
            )
            == so_file.resolve()
        )
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_120",
                source_dir=None,  # Stripped Open-Core runtime
                torch_version="2.14.0+cu130",
                cuda_version="13.0",
            )
            == so_file.resolve()
        )
        # Rejects uncovered SM (sm_100 not in manifest archs).
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_100",
                source_dir=None,
                torch_version="2.14.0+cu130",
                cuda_version="13.0",
            )
            is None
        )
        # Rejects mismatched torch minor ABI or CUDA major ABI.
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_86",
                source_dir=None,
                torch_version="2.15.0+cu130",
                cuda_version="13.0",
            )
            is None
        )
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_86",
                source_dir=None,
                torch_version="2.14.0+cu128",
                cuda_version="12.8",
            )
            is None
        )

    # Whenever live `csrc/` exists, editing a source file invalidates cache under BOTH
    # BITLOOM_JIT_CACHE_DIR and BITLOOM_PREBUILT_KERNELS_DIR; when `csrc/` is absent
    # (stripped Open-Core runtime), the prebuilt `.so` still loads cleanly.
    (src_dir / "escape_int6_cuda.cu").write_text("// kernel v2 edited\n", encoding="utf-8")
    for env_stale in (
        {jit_mod.JIT_CACHE_ENV: str(prebuilt_dir)},
        {jit_mod.PREBUILT_KERNELS_ENV: str(prebuilt_dir)},
    ):
        with mock.patch.dict(os.environ, env_stale, clear=True):
            assert (
                jit_mod.find_prebuilt_extension_so(
                    "escape_int6",
                    target_arch="sm_86",
                    source_dir=src_dir,
                    torch_version="2.14.0+cu130",
                    cuda_version="13.0",
                )
                is None
            )
            assert (
                jit_mod.find_prebuilt_extension_so(
                    "escape_int6",
                    target_arch="sm_86",
                    source_dir=tmp_path / "missing_csrc",
                    torch_version="2.14.0+cu130",
                    cuda_version="13.0",
                )
                == so_file.resolve()
            )


def test_find_prebuilt_so_filename_fallback_without_manifest(tmp_path: Path) -> None:
    prebuilt_dir = tmp_path / "flat_prebuilt"
    prebuilt_dir.mkdir()
    flat_so = prebuilt_dir / "bitloom_qat_mxfp4_sm_80_86_120_0123456789ab.so"
    flat_so.write_bytes(b"\x7fELF")

    wildcard_so = prebuilt_dir / "bitloom_bitmap_fp8.so"
    wildcard_so.write_bytes(b"\x7fELF")

    with mock.patch.dict(os.environ, {jit_mod.PREBUILT_KERNELS_ENV: str(prebuilt_dir)}, clear=True):
        assert (
            jit_mod.find_prebuilt_extension_so("qat_mxfp4", target_arch="sm_86")
            == flat_so.resolve()
        )
        assert jit_mod.find_prebuilt_extension_so("qat_mxfp4", target_arch="sm_89") is None
        assert (
            jit_mod.find_prebuilt_extension_so("bitmap_fp8", target_arch="sm_89")
            == wildcard_so.resolve()
        )


def _make_fake_torch(
    loaded_paths: list[str], capability: tuple[int, int] = (8, 9)
) -> types.ModuleType:
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.14.0+cu130"
    fake_torch.version = types.SimpleNamespace(cuda="13.0")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_capability=lambda _dev=0: capability,
    )
    fake_torch.ops = types.SimpleNamespace(load_library=lambda path: loaded_paths.append(path))
    return fake_torch


def test_all_five_loaders_zero_nvcc_and_stripped_csrc_runtime(tmp_path: Path) -> None:
    prebuilt_dir = tmp_path / "prebuilt"
    prebuilt_dir.mkdir()
    extensions_manifest: dict[str, dict[str, object]] = {}
    expected_so: dict[str, Path] = {}
    for spec in jit_mod.KERNEL_EXTENSION_SPECS:
        rel = f"bitloom_{spec.name}_sm_80_86_89_90_120/bitloom_{spec.name}_sm_80_86_89_90_120.so"
        so = prebuilt_dir / rel
        so.parent.mkdir(parents=True)
        so.write_bytes(b"\x7fELF-mock")
        expected_so[spec.name] = so.resolve()
        extensions_manifest[spec.name] = {
            "so_relpath": rel,
            "archs": ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
            "torch_version": "2.14.0+cu130",
            "cuda_version": "13.0",
        }
    (prebuilt_dir / jit_mod.MANIFEST_FILENAME).write_text(
        json.dumps({"schema_version": 1, "extensions": extensions_manifest}),
        encoding="utf-8",
    )

    loaded_paths: list[str] = []
    fake_torch = _make_fake_torch(loaded_paths, capability=(8, 9))
    stripped_csrc = tmp_path / "nonexistent_csrc"

    loaders = [
        (
            "escape_int6",
            jit_mod,
            "_LOADED_SO_PATH",
            jit_mod.is_escape_int6_cuda_available,
            jit_mod.load_escape_int6_extension,
        ),
        (
            "bitmap_bf16",
            bitmap_bf16_mod,
            "_LOADED_BITMAP_SO_PATH",
            bitmap_bf16_mod.is_bitmap_bf16_cuda_available,
            bitmap_bf16_mod.load_bitmap_bf16_extension,
        ),
        (
            "bitmap_fp8",
            bitmap_fp8_mod,
            "_LOADED_BITMAP_FP8_SO_PATH",
            bitmap_fp8_mod.is_bitmap_fp8_cuda_available,
            bitmap_fp8_mod.load_bitmap_fp8_extension,
        ),
        (
            "afp8_prefill",
            afp8_mod,
            "_LOADED_AFP8_SO_PATH",
            afp8_mod.is_afp8_prefill_cuda_available,
            afp8_mod.load_afp8_prefill_extension,
        ),
        (
            "qat_mxfp4",
            qat_mxfp4_mod,
            "_LOADED_QAT_MXFP4_SO_PATH",
            qat_mxfp4_mod.is_qat_mxfp4_cuda_available,
            qat_mxfp4_mod.load_qat_mxfp4_extension,
        ),
        (
            "lut5_sel",
            lut5_sel_mod,
            "_LOADED_LUT5_SEL_SO_PATH",
            lut5_sel_mod.is_lut5_sel_cuda_available,
            lut5_sel_mod.load_lut5_sel_extension,
        ),
        (
            "lut4_silver",
            lut4_silver_mod,
            "_LOADED_LUT4_SILVER_SO_PATH",
            lut4_silver_mod.is_lut4_silver_cuda_available,
            lut4_silver_mod.load_lut4_silver_extension,
        ),
    ]

    def _forbid_compile(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("compile_kernel_extension must NOT be called when prebuilt .so exists")

    env = {
        jit_mod.PREBUILT_KERNELS_ENV: str(prebuilt_dir),
        jit_mod.CSRC_DIR_ENV: str(stripped_csrc),
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch("bitloom_kernels.jit.shutil.which", return_value=None),
        mock.patch("bitloom_kernels.jit.detect_nvidia_cuda_home", return_value=None),
        mock.patch("bitloom_kernels.jit.compile_kernel_extension", side_effect=_forbid_compile),
    ):
        for name, mod, attr, avail_fn, load_fn in loaders:
            prev = getattr(mod, attr)
            setattr(mod, attr, None)
            try:
                assert avail_fn() is True, (
                    f"{name} should be available via prebuilt .so without nvcc/csrc"
                )
                so = load_fn()
                assert so == expected_so[name]
                assert str(expected_so[name]) in loaded_paths
            finally:
                setattr(mod, attr, prev)

    # Without prebuilt dir and csrc/, availability is False and load gives an actionable error.
    with (
        mock.patch.dict(os.environ, {jit_mod.CSRC_DIR_ENV: str(stripped_csrc)}, clear=True),
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch("bitloom_kernels.jit.shutil.which", return_value=None),
        mock.patch("bitloom_kernels.jit.detect_nvidia_cuda_home", return_value=None),
    ):
        prev = jit_mod._LOADED_SO_PATH
        jit_mod._LOADED_SO_PATH = None
        try:
            assert jit_mod.is_escape_int6_cuda_available() is False
            with pytest.raises(RuntimeError, match="BITLOOM_PREBUILT_KERNELS_DIR"):
                jit_mod.load_escape_int6_extension()
        finally:
            jit_mod._LOADED_SO_PATH = prev


# ---------------------------------------------------------------------------
# 2. Multi-SM fatbin builder CLI (`scripts/build_fatbin_cache.py`)
# ---------------------------------------------------------------------------


def test_build_fatbin_cache_dry_run_cli_and_subsetting(tmp_path: Path) -> None:
    env = os.environ.copy()
    if not jit_mod.csrc_root_dir().is_dir():
        # In an Open-Core stripped checkout (`csrc/` omitted), verify fail-fast error
        # without sources AND end-to-end dry-run planning with a synthetic `BITLOOM_CSRC_DIR`.
        with pytest.raises(FileNotFoundError, match="missing required CUDA source files"):
            fatbin_builder.build_fatbin_cache(cache_dir=tmp_path / "no_csrc", dry_run=True)
        synth_csrc = tmp_path / "synth_csrc"
        for spec in jit_mod.KERNEL_EXTENSION_SPECS:
            ext_dir = synth_csrc / spec.csrc_subdir
            ext_dir.mkdir(parents=True)
            for fname in spec.required_files:
                (ext_dir / fname).write_text(
                    f"// synthetic {spec.name}/{fname}\n",
                    encoding="utf-8",
                )
        env[jit_mod.CSRC_DIR_ENV] = str(synth_csrc)

    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "build_fatbin_cache.py"),
            "--dry-run",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema_version"] == 1
    assert payload["dry_run"] is True
    assert payload["archs"] == ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"]
    assert payload["arch_tag"] == "sm_80_86_89_90_120"
    assert set(payload["extensions"].keys()) == {
        "escape_int6",
        "bitmap_bf16",
        "bitmap_fp8",
        "afp8_prefill",
        "qat_mxfp4",
        "lut5_sel",
        "lut4_silver",
    }
    total_ops = sum(len(ext["ops"]) for ext in payload["extensions"].values())
    assert total_ops == 30
    assert "afp8_escape_int7_v2_gemm" in payload["extensions"]["afp8_prefill"]["ops"]
    assert "afp8_escape_int7_v2_moe_gemm" in payload["extensions"]["afp8_prefill"]["ops"]
    for ext in payload["extensions"].values():
        assert len(ext["source_sha256"]) == 64
        assert not Path(ext["so_relpath"]).is_absolute()
        assert ext["so_relpath"].endswith(".so")

    subset = fatbin_builder.resolve_extension_specs(["escape_int6,qat_mxfp4", "escape_int6"])
    assert [s.name for s in subset] == ["escape_int6", "qat_mxfp4"]

    with pytest.raises(ValueError, match="Unsupported CUDA architecture"):
        fatbin_builder.build_fatbin_cache(archs="invalid_arch", cache_dir=tmp_path, dry_run=True)


# ---------------------------------------------------------------------------
# 3. 14-file `vllm-bitloom` surgical overlay & version assertion
# ---------------------------------------------------------------------------


def test_checked_in_vllm_bitloom_patch_and_manifest_integrity() -> None:
    patch_path = _REPO_ROOT / "docker" / "patches" / "vllm-bitloom-v0.35.0.patch"
    manifest_path = _REPO_ROOT / "docker" / "patches" / "vllm-bitloom-manifest.json"
    assert patch_path.is_file()
    assert manifest_path.is_file()

    patch_bytes = patch_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["base_vllm_version"] == "0.35.0"
    assert manifest["file_count"] == 27
    assert manifest["patch_sha256"] == hashlib.sha256(patch_bytes).hexdigest()

    parsed = overlay.parse_unified_diff(patch_bytes.decode("utf-8"))
    assert len(parsed) == 27
    paths = [fp.rel_path for fp in parsed]
    assert paths == [entry["path"] for entry in manifest["files"]]
    new_files = {fp.rel_path for fp in parsed if fp.is_new_file}
    assert new_files == {
        "vllm/model_executor/kernels/mhc/sensenova_loop.py",
        "vllm/model_executor/layers/sensenova_loop_mhc.py",
        "vllm/model_executor/models/sensenova_loop.py",
        "vllm/transformers_utils/configs/sensenova_loop.py",
    }
    for rel_path in paths:
        assert rel_path.startswith("vllm/")
        assert rel_path.endswith(".py")

    required_surgical_files = {
        "vllm/config/engram.py",
        "vllm/model_executor/kernels/mhc/sensenova_loop.py",
        "vllm/model_executor/layers/logits_processor.py",
        "vllm/model_executor/layers/quantization/__init__.py",
        "vllm/model_executor/layers/sensenova_loop_mhc.py",
        "vllm/model_executor/layers/vocab_parallel_embedding.py",
        "vllm/model_executor/models/config.py",
        "vllm/model_executor/models/gemma4.py",
        "vllm/model_executor/models/gemma4_mtp.py",
        "vllm/model_executor/models/qwen3_5.py",
        "vllm/model_executor/models/registry.py",
        "vllm/model_executor/models/sensenova_loop.py",
        "vllm/models/deepseek_v41/common/engram.py",
        "vllm/models/qwen3_5/nvidia/model.py",
        "vllm/models/qwen4_exp/nvidia/model.py",
        "vllm/models/qwen4_exp/nvidia/ngram_embedding.py",
        "vllm/transformers_utils/config.py",
        "vllm/transformers_utils/configs/__init__.py",
        "vllm/transformers_utils/configs/sensenova_loop.py",
        "vllm/v1/worker/extensible_kv_cache.py",
        "vllm/v1/worker/gpu/sample/prompt_logprob.py",
        "vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py",
        "vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py",
        "vllm/v1/worker/gpu_worker.py",
    }
    assert required_surgical_files.issubset(set(paths))


def test_overlay_version_assertion_pure_python_guard_and_apply_cycle(tmp_path: Path) -> None:
    # ADR-0004 pure-Python boundary & path traversal guard
    with pytest.raises(ValueError, match="ADR-0004"):
        overlay.validate_overlay_relpath("vllm/csrc/kernel.cu")
    with pytest.raises(ValueError, match="Unsafe overlay path"):
        overlay.validate_overlay_relpath("vllm/../etc/passwd.py")
    with pytest.raises(ValueError, match="must live under"):
        overlay.validate_overlay_relpath("scripts/other.py")

    # Synthetic vLLM tree with version assertion tests
    vllm_dir = tmp_path / "site-packages" / "vllm"
    (vllm_dir / "v1" / "worker").mkdir(parents=True)
    (vllm_dir / "__init__.py").write_text("", encoding="utf-8")
    (vllm_dir / "_version.py").write_text("__version__ = version = '0.36.0'\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="vLLM version mismatch"):
        overlay.assert_vllm_version(vllm_dir, expected_version="0.35.0")

    (vllm_dir / "_version.py").write_text(
        "__version__ = version = '0.35.0+cu132'\n", encoding="utf-8"
    )
    assert overlay.assert_vllm_version(vllm_dir, expected_version="0.35.0") == "0.35.0+cu132"

    # Synthetic patch apply (modified + newly added file) + idempotency + verify + tamper detection
    target_rel = "vllm/v1/worker/sample_hook.py"
    target_file = vllm_dir / "v1" / "worker" / "sample_hook.py"
    orig_text = "def compute(x):\n    return x + 1\n"
    patched_text = "def compute(x):\n    # bitloom surgical hook\n    return x + 2\n"
    target_file.write_text(orig_text, encoding="utf-8")

    added_rel = "vllm/model_executor/models/sample_new_model.py"
    added_file = vllm_dir / "model_executor" / "models" / "sample_new_model.py"
    added_text = "VALUE = 42\n"

    patch_file = tmp_path / "synthetic.patch"
    patch_file.write_text(
        "\n".join(
            [
                f"diff --git a/{target_rel} b/{target_rel}",
                f"--- a/{target_rel}",
                f"+++ b/{target_rel}",
                "@@ -1,2 +1,3 @@",
                " def compute(x):",
                "-    return x + 1",
                "+    # bitloom surgical hook",
                "+    return x + 2",
                f"diff --git a/{added_rel} b/{added_rel}",
                "new file mode 100644",
                "--- /dev/null",
                f"+++ b/{added_rel}",
                "@@ -0,0 +1 @@",
                "+VALUE = 42",
                "",
            ]
        ),
        encoding="utf-8",
    )
    manifest_file = tmp_path / "synthetic-manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_vllm_version": "0.35.0",
                "files": [
                    {
                        "path": target_rel,
                        "base_sha256": hashlib.sha256(orig_text.encode()).hexdigest(),
                        "patched_sha256": hashlib.sha256(patched_text.encode()).hexdigest(),
                    },
                    {
                        "path": added_rel,
                        "is_new_file": True,
                        "base_sha256": None,
                        "patched_sha256": hashlib.sha256(added_text.encode()).hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    dry = overlay.apply_overlay(
        vllm_pkg_dir=vllm_dir,
        patch_path=patch_file,
        manifest_path=manifest_file,
        dry_run=True,
    )
    assert dry["files"][0]["status"] == "would_patch"
    assert dry["files"][1]["status"] == "would_create"
    assert target_file.read_text(encoding="utf-8") == orig_text
    assert not added_file.exists()

    applied = overlay.apply_overlay(
        vllm_pkg_dir=vllm_dir,
        patch_path=patch_file,
        manifest_path=manifest_file,
    )
    assert applied["files"][0]["status"] == "patched"
    assert applied["files"][1]["status"] == "created"
    assert target_file.read_text(encoding="utf-8") == patched_text
    assert added_file.read_text(encoding="utf-8") == added_text

    # Re-applying is strictly idempotent.
    reapplied = overlay.apply_overlay(
        vllm_pkg_dir=vllm_dir,
        patch_path=patch_file,
        manifest_path=manifest_file,
    )
    assert reapplied["files"][0]["status"] == "already_applied"
    assert reapplied["files"][1]["status"] == "already_applied"

    verified = overlay.verify_overlay(vllm_pkg_dir=vllm_dir, manifest_path=manifest_file)
    assert verified["verified"] is True

    # Tampering with a patched file fails verification.
    target_file.write_text(patched_text + "# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Overlay integrity check failed"):
        overlay.verify_overlay(vllm_pkg_dir=vllm_dir, manifest_path=manifest_file)


# ---------------------------------------------------------------------------
# 4. Dockerfile, Compose, README & Sanitization checks
# ---------------------------------------------------------------------------


def test_dockerfile_multistage_open_core_and_sanitized() -> None:
    dockerfile = _REPO_ROOT / "docker" / "Dockerfile.vllm-bitloom"
    entrypoint = _REPO_ROOT / "docker" / "entrypoint.sh"
    assert dockerfile.is_file()
    assert entrypoint.is_file()

    text = dockerfile.read_text(encoding="utf-8")
    assert "ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0" in text
    assert "FROM ${BASE_IMAGE} AS builder" in text
    assert "FROM ${BASE_IMAGE} AS runtime-base" in text
    assert "FROM runtime-csrc-${BITLOOM_STRIP_CSRC} AS runtime" in text
    assert 'ARG BITLOOM_CUDA_ARCHS="sm_80;sm_86;sm_89;sm_90;sm_120"' in text
    assert 'ARG BITLOOM_STRIP_CSRC="1"' in text
    assert "scripts/build_fatbin_cache.py" in text
    assert "apply_vllm_bitloom_overlay.py" in text
    assert "COPY --from=builder" in text
    assert "BITLOOM_PREBUILT_KERNELS_DIR=" in text
    assert "BITLOOM_JIT_CACHE_DIR=" in text
    assert 'PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"' in text
    assert "git clone" not in text

    # Default final stage MUST be `runtime` (NOT `dev`), so default `docker build`
    # without `--target` produces the zero-`csrc/` Open-Core runtime image.
    from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
    assert from_lines[-1].endswith(" AS runtime"), (
        f"Final default stage must be `runtime` (got {from_lines[-1]!r}); "
        "placing `dev` last would leak `packages/kernels/csrc/` into default builds!"
    )

    ep_text = entrypoint.read_text(encoding="utf-8")
    assert "apply_vllm_bitloom_overlay.py" in ep_text
    assert "--verify" in ep_text


def test_compose_templates_and_readme_cover_all_deployments() -> None:
    compose_path = _REPO_ROOT / "docker" / "compose.gemma4-gold.yml"
    readme_path = _REPO_ROOT / "docker" / "README.md"
    assert compose_path.is_file()
    assert readme_path.is_file()

    compose_text = compose_path.read_text(encoding="utf-8")
    for required_token in (
        "ghcr.io/zji996/vllm-bitloom:v0.35.0",
        'profiles: ["single-gpu"]',
        'profiles: ["dual-gpu-tp2"]',
        'profiles: ["dual-gpu-ep2"]',
        'profiles: ["cohosted-speech"]',
        "BITLOOM_HUB:",
        "bitloom-cache:/cache",
        "ASSISTANT_DIR",
        "VLLM_BITLOOM_AUTO_KV: fill",
        "VLLM_BITLOOM_AUTO_KV: fit",
        "PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True",
        "VLLM_BITLOOM_AUTO_KV_LOCK_DIR: /var/run/bitloom-locks",
        "BITLOOM_PREBUILT_KERNELS_DIR: /opt/bitloom/prebuilt",
        "--speculative-config",
        '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}',
        "--enable-expert-parallel",
        "bitloom-tts:",
        "bitloom-asr:",
        "bitloom-gpu-locks:",
    ):
        assert required_token in compose_text, (
            f"Missing {required_token!r} in compose.gemma4-gold.yml"
        )

    readme_text = readme_path.read_text(encoding="utf-8")
    for section_token in (
        "ghcr.io/zji996/vllm-bitloom:v0.35.0",
        "Dockerfile.vllm-bitloom",
        "BITLOOM_STRIP_CSRC",
        "BITLOOM_PREBUILT_KERNELS_DIR",
        "build_fatbin_cache.py",
        "apply_vllm_bitloom_overlay.py",
        "single-gpu",
        "dual-gpu-tp2",
        "dual-gpu-ep2",
        "cohosted-speech",
        "expandable_segments:True",
        "BITLOOM_HUB",
    ):
        assert section_token in readme_text, f"Missing {section_token!r} in docker/README.md"

    # Zero sanitization violations across all docker/ and build script deliverables.
    files_to_scan = [
        "scripts/build_fatbin_cache.py",
        "scripts/publish_ghcr.sh",
        "docker/apply_vllm_bitloom_overlay.py",
        "docker/entrypoint.sh",
        "docker/Dockerfile.vllm-bitloom",
        "docker/compose.gemma4-gold.yml",
        "docker/README.md",
        "docker/patches/vllm-bitloom-manifest.json",
        "docker/patches/vllm-bitloom-v0.35.0.patch",
    ]
    _, violations = sanitizer.scan_repo(_REPO_ROOT, rel_paths=files_to_scan)
    assert violations == [], f"Sanitization violations found: {violations}"


def test_publish_ghcr_script_dry_run_and_argument_validation(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "publish_ghcr.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK), "scripts/publish_ghcr.sh must be executable"

    # Syntax check via `bash -n`.
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True, text=True)

    # `--help` succeeds cleanly.
    help_proc = subprocess.run([str(script), "--help"], check=True, capture_output=True, text=True)
    assert "--owner" in help_proc.stdout
    assert "--also-latest" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout

    # `--owner` upper-case is normalized to lowercase OCI namespace; `--also-latest` adds `:latest`.
    dry = subprocess.run(
        [
            str(script),
            "--owner",
            "BitLoom-Org",
            "--tag",
            "v0.35.0",
            "--source-image",
            "bitloom/vllm-bitloom:v0.35.0",
            "--also-latest",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "DRY-RUN PLAN" in dry.stdout
    assert "ghcr.io/bitloom-org/vllm-bitloom:v0.35.0" in dry.stdout
    assert "ghcr.io/bitloom-org/vllm-bitloom:latest" in dry.stdout
    assert "zero-csrc" in dry.stdout
    assert "7-ext (30 ops)" in dry.stdout
    assert "modelscope" in dry.stdout
    assert "BITLOOM_HUB" in dry.stdout

    script_text = script.read_text(encoding="utf-8")
    for audit_marker in (
        '"lut5_sel"',
        '"lut4_silver"',
        "total_ops != 30",
        'importlib.import_module("modelscope")',
        "BITLOOM_HUB",
    ):
        assert audit_marker in script_text, f"Missing {audit_marker!r} in publish_ghcr.sh"

    # `GHCR_OWNER` env var works without `--owner`, and default tag/source are applied.
    env_with_owner = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GHCR_OWNER": "demo-user"}
    dry_env = subprocess.run(
        [str(script), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        env=env_with_owner,
    )
    assert "ghcr.io/demo-user/vllm-bitloom:v0.35.0" in dry_env.stdout
    assert ":latest" not in dry_env.stdout

    # Dynamic fallback to `gh api user -q .login` when `--owner` and `GHCR_OWNER` are omitted.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gh = fake_bin / "gh"
    fake_gh.write_text("#!/usr/bin/env bash\necho dynamic-owner\n", encoding="utf-8")
    fake_gh.chmod(0o755)
    dry_gh = subprocess.run(
        [str(script), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
    )
    assert "ghcr.io/dynamic-owner/vllm-bitloom:v0.35.0" in dry_gh.stdout

    # Missing owner when `gh` is absent fails with an actionable error.
    no_gh_dir = tmp_path / "empty_bin"
    no_gh_dir.mkdir()
    missing_owner = subprocess.run(
        ["/bin/bash", str(script), "--dry-run"],
        capture_output=True,
        text=True,
        env={"PATH": str(no_gh_dir)},
    )
    assert missing_owner.returncode != 0
    assert "GHCR owner not specified" in missing_owner.stderr

    # Invalid owner, invalid tag, missing value, and unknown option all fail fast.
    for bad_args in (
        ["--owner", "bad/owner", "--dry-run"],
        ["--owner", "ok-owner", "--tag", "bad tag!", "--dry-run"],
        ["--owner"],
        ["--unknown-flag", "--owner", "ok-owner", "--dry-run"],
    ):
        bad_proc = subprocess.run(
            [str(script), *bad_args],
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        assert bad_proc.returncode != 0, f"Expected failure for args={bad_args}"


# ---------------------------------------------------------------------------
# 6. Runtime entrypoint ModelScope auto-detection (BITLOOM_HUB)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _local_probe_server(
    *,
    status_code: int = 200,
    allow_head: bool = True,
    location: str | None = None,
) -> Iterator[tuple[str, list[str]]]:
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def _respond(self, code: int) -> None:
            self.send_response(code)
            if location is not None:
                self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self) -> None:  # noqa: N802
            hits.append("HEAD")
            self._respond(status_code if allow_head else 405)

        def do_GET(self) -> None:  # noqa: N802
            hits.append("GET")
            self._respond(status_code)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/", hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _unused_local_probe_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/"


def _run_entrypoint(
    tmp_path: Path,
    args: list[str],
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    entrypoint = _REPO_ROOT / "docker" / "entrypoint.sh"
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(exist_ok=True)
    fake_vllm = fake_bin / "vllm"
    fake_vllm.write_text(
        "#!/usr/bin/env bash\n"
        'printf "VLLM_USE_MODELSCOPE=%s\\n" "${VLLM_USE_MODELSCOPE-<unset>}"\n'
        'printf "ARGS=%s\\n" "$*"\n',
        encoding="utf-8",
    )
    fake_vllm.chmod(0o755)

    py_dir = str(Path(sys.executable).resolve().parent)
    env: dict[str, str] = {
        "PATH": f"{fake_bin}:{py_dir}:/usr/bin:/bin",
        "BITLOOM_VERIFY_OVERLAY_ON_START": "0",
        "BITLOOM_MODELSCOPE_PROBE_TIMEOUT": "0.5",
    }
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        ["bash", str(entrypoint), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_entrypoint_hub_auto_reachable_enables_modelscope(tmp_path: Path) -> None:
    entrypoint = _REPO_ROOT / "docker" / "entrypoint.sh"
    subprocess.run(["bash", "-n", str(entrypoint)], check=True, capture_output=True, text=True)

    expected_log = (
        "[bitloom] ModelScope reachable -> VLLM_USE_MODELSCOPE=1 "
        "(set BITLOOM_HUB=huggingface to force Hugging Face)"
    )

    # Default (BITLOOM_HUB unset -> auto) and explicit BITLOOM_HUB=auto on HTTP 200.
    with _local_probe_server(status_code=200) as (probe_url, hits):
        proc = _run_entrypoint(
            tmp_path,
            ["serve", "/models/demo"],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert proc.returncode == 0, proc.stderr
        assert "VLLM_USE_MODELSCOPE=1" in proc.stdout
        assert "ARGS=serve /models/demo" in proc.stdout
        assert expected_log in proc.stderr
        assert hits == ["HEAD"]

        # Default no-arg entrypoint (`exec vllm --help`) also resolves BITLOOM_HUB.
        hits.clear()
        default_proc = _run_entrypoint(
            tmp_path,
            [],
            {"BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert default_proc.returncode == 0, default_proc.stderr
        assert "VLLM_USE_MODELSCOPE=1" in default_proc.stdout
        assert "ARGS=--help" in default_proc.stdout
        assert hits == ["HEAD"]

        # Non-vllm passthrough command must not trigger probing or set VLLM_USE_MODELSCOPE.
        hits.clear()
        passthrough = _run_entrypoint(
            tmp_path,
            ["bash", "-c", 'printf "PASSTHROUGH=%s\\n" "${VLLM_USE_MODELSCOPE-<unset>}"'],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert passthrough.returncode == 0, passthrough.stderr
        assert "PASSTHROUGH=<unset>" in passthrough.stdout
        assert hits == []

    # HTTP 3xx redirect counts as reachable without following the redirect target.
    with _local_probe_server(status_code=302, location="http://127.0.0.1:1/unreachable") as (
        probe_url,
        hits,
    ):
        proc_302 = _run_entrypoint(
            tmp_path,
            ["serve", "/models/demo"],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert proc_302.returncode == 0, proc_302.stderr
        assert "VLLM_USE_MODELSCOPE=1" in proc_302.stdout
        assert hits == ["HEAD"]

    # Server rejecting HEAD with 405 falls back cleanly to GET.
    with _local_probe_server(status_code=200, allow_head=False) as (probe_url, hits):
        proc_get = _run_entrypoint(
            tmp_path,
            ["serve", "/models/demo"],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert proc_get.returncode == 0, proc_get.stderr
        assert "VLLM_USE_MODELSCOPE=1" in proc_get.stdout
        assert hits == ["HEAD", "GET"]


def test_entrypoint_hub_auto_unreachable_falls_back_cleanly(tmp_path: Path) -> None:
    unreachable_url = _unused_local_probe_url()
    proc = _run_entrypoint(
        tmp_path,
        ["serve", "/models/demo"],
        {
            "BITLOOM_HUB": "auto",
            "BITLOOM_MODELSCOPE_PROBE_URL": unreachable_url,
            "BITLOOM_MODELSCOPE_PROBE_TIMEOUT": "0.2",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "VLLM_USE_MODELSCOPE=<unset>" in proc.stdout
    assert "ModelScope reachable" not in proc.stderr

    # HTTP 5xx must also fall back silently without crashing under `set -euo pipefail`.
    with _local_probe_server(status_code=503) as (probe_url, _hits):
        proc_503 = _run_entrypoint(
            tmp_path,
            ["serve", "/models/demo"],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert proc_503.returncode == 0, proc_503.stderr
        assert "VLLM_USE_MODELSCOPE=<unset>" in proc_503.stdout
        assert "ModelScope reachable" not in proc_503.stderr


def test_entrypoint_hub_huggingface_skips_probe(tmp_path: Path) -> None:
    with _local_probe_server(status_code=200) as (probe_url, hits):
        proc = _run_entrypoint(
            tmp_path,
            ["serve", "/models/demo"],
            {"BITLOOM_HUB": "huggingface", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert proc.returncode == 0, proc.stderr
        assert "VLLM_USE_MODELSCOPE=<unset>" in proc.stdout
        assert "ModelScope reachable" not in proc.stderr
        assert hits == []


def test_entrypoint_hub_modelscope_forces_without_probe(tmp_path: Path) -> None:
    unreachable_url = _unused_local_probe_url()
    proc = _run_entrypoint(
        tmp_path,
        ["serve", "/models/demo"],
        {
            "BITLOOM_HUB": "modelscope",
            "BITLOOM_MODELSCOPE_PROBE_URL": unreachable_url,
            "BITLOOM_MODELSCOPE_PROBE_TIMEOUT": "0.2",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "VLLM_USE_MODELSCOPE=1" in proc.stdout


def test_entrypoint_hub_respects_explicit_env_and_offline_flags(tmp_path: Path) -> None:
    with _local_probe_server(status_code=200) as (probe_url, hits):
        # Explicit VLLM_USE_MODELSCOPE=0 is preserved (even under BITLOOM_HUB=auto or modelscope).
        for hub_mode in ("auto", "modelscope"):
            hits.clear()
            proc_explicit = _run_entrypoint(
                tmp_path,
                ["serve", "/models/demo"],
                {
                    "BITLOOM_HUB": hub_mode,
                    "VLLM_USE_MODELSCOPE": "0",
                    "BITLOOM_MODELSCOPE_PROBE_URL": probe_url,
                },
            )
            assert proc_explicit.returncode == 0, proc_explicit.stderr
            assert "VLLM_USE_MODELSCOPE=0" in proc_explicit.stdout
            assert hits == []

        # Offline flags suppress probing and never inject VLLM_USE_MODELSCOPE.
        for offline_var in ("HF_HUB_OFFLINE", "MODELSCOPE_OFFLINE"):
            hits.clear()
            proc_offline = _run_entrypoint(
                tmp_path,
                ["serve", "/models/demo"],
                {
                    "BITLOOM_HUB": "auto",
                    offline_var: "1",
                    "BITLOOM_MODELSCOPE_PROBE_URL": probe_url,
                },
            )
            assert proc_offline.returncode == 0, proc_offline.stderr
            assert "VLLM_USE_MODELSCOPE=<unset>" in proc_offline.stdout
            assert hits == []


def test_entrypoint_local_path_skips_modelscope_probe(tmp_path: Path) -> None:
    local_model_dir = tmp_path / "local_model"
    local_model_dir.mkdir()
    (local_model_dir / "config.json").write_text("{}", encoding="utf-8")
    local_file = tmp_path / "weights.safetensors"
    local_file.write_bytes(b"fake")

    with _local_probe_server(status_code=200) as (probe_url, hits):
        for argv in (
            ["serve", str(local_model_dir), "--quantization", "bitloom"],
            ["serve", "--model", str(local_model_dir)],
            ["serve", f"--model={local_file}"],
        ):
            hits.clear()
            proc = _run_entrypoint(
                tmp_path,
                argv,
                {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
            )
            assert proc.returncode == 0, proc.stderr
            assert "VLLM_USE_MODELSCOPE=<unset>" in proc.stdout
            assert "ModelScope reachable" not in proc.stderr
            assert hits == [], f"Expected probe skip for local path argv={argv}, got hits={hits}"

        # Remote hub ID still probes normally under BITLOOM_HUB=auto.
        hits.clear()
        remote_proc = _run_entrypoint(
            tmp_path,
            ["serve", "kuohao/Qwen3.5-4B-BitLoom-Gold"],
            {"BITLOOM_HUB": "auto", "BITLOOM_MODELSCOPE_PROBE_URL": probe_url},
        )
        assert remote_proc.returncode == 0, remote_proc.stderr
        assert "VLLM_USE_MODELSCOPE=1" in remote_proc.stdout
        assert hits == ["HEAD"]


def test_modelscope_not_exist_guard_wraps_vllm_repo_utils(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModelScope NotExistError for absent optional files must map to None, not crash."""
    import types

    from bitloom_vllm.plugin import _install_modelscope_not_exist_guard

    class NotExistError(Exception):
        __module__ = "modelscope.hub.errors"

    class OtherError(Exception):
        __module__ = "builtins"

    def fake_try_download(model: str, file_name: str, revision: str | None) -> str | None:
        if file_name == "processor_config.json":
            raise NotExistError(f"The file path: {file_name} not exist in: {model}")
        if file_name == "boom.json":
            raise OtherError("network failure")
        return f"/cache/{file_name}"

    fake_vllm = types.ModuleType("vllm")
    fake_tu = types.ModuleType("vllm.transformers_utils")
    fake_ru = types.ModuleType("vllm.transformers_utils.repo_utils")
    fake_ru._try_download_from_hf_hub = fake_try_download  # type: ignore[attr-defined]
    fake_tu.repo_utils = fake_ru  # type: ignore[attr-defined]
    fake_vllm.transformers_utils = fake_tu  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils", fake_tu)
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.repo_utils", fake_ru)

    assert _install_modelscope_not_exist_guard() is True
    # Idempotent second call
    assert _install_modelscope_not_exist_guard() is True

    guarded = fake_ru._try_download_from_hf_hub  # type: ignore[attr-defined]
    assert guarded("kuohao/Qwen3.5-4B-BitLoom-Gold", "processor_config.json", "main") is None
    assert (
        guarded("kuohao/Qwen3.5-4B-BitLoom-Gold", "preprocessor_config.json", "main")
        == "/cache/preprocessor_config.json"
    )
    with pytest.raises(OtherError, match="network failure"):
        guarded("kuohao/Qwen3.5-4B-BitLoom-Gold", "boom.json", "main")
