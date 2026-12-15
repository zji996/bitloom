"""Tests for sanitization guard, CUDA 12/13 multi-SM toolchain, and packaging hygiene."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import check_sanitization as sanitizer  # noqa: E402
from bitloom_kernels.jit import (  # noqa: E402
    _normalize_arch,
    _prepare_cudart_ldflags,
    build_gencode_flags,
    collect_cuda_include_paths,
    detect_nvidia_cuda_home,
    ensure_cuda_build_toolchain,
    parse_arch_specs,
)

# ---------------------------------------------------------------------------
# 1. Sanitization guard unit & regression tests
# ---------------------------------------------------------------------------


def test_sanitization_detects_all_forbidden_classes(tmp_path: Path) -> None:
    samples = [
        ("private-ip", "host = " + "192." + "168.1.42"),
        ("private-ip", "addr = " + "10." + "0.0.7"),
        ("private-ip", "net = " + "172." + "16.5.9"),
        ("personal-home-path", "path = " + "/ho" + "me/alice/project"),
        ("personal-home-path", "mac = " + "/Us" + "ers/bob/models"),
        ("internal-storage-path", "dir = " + "/mn" + "t/nas/weights"),
        ("internal-storage-path", "dir = /models/" + "@mo" + "dels/x"),
        ("internal-hostname", "ssh " + "lan-1-" + "18"),
        ("internal-hostname", "host=" + "egress-" + "01"),
        ("local-venv-path", "python=" + ".local/dev-" + "venv/bin/python"),
        ("secret-token", "OPENAI_API_KEY=" + "sk-" + "AbCdEfGh12345678"),
        ("secret-token", "GH_TOKEN=" + "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2"),
        ("secret-token", "-----BEGIN " + "RSA PRIVATE KEY-----"),
    ]
    for expected_rule, line in samples:
        violations = sanitizer.scan_text(line, "synthetic.txt")
        rule_ids = {v.rule_id for v in violations}
        assert expected_rule in rule_ids, f"Expected {expected_rule} for {line!r}, got {rule_ids}"

    # Generic `sanitize: allow` must NOT bypass `secret-token`.
    secret_line = "KEY=" + "sk-" + "AbCdEfGh12345678  # sanitize: allow"
    assert {v.rule_id for v in sanitizer.scan_text(secret_line, "s.txt")} == {"secret-token"}

    # Optional untracked local extra rules file works when present.
    extra_file = tmp_path / "extra.txt"
    extra_file.write_text("# comment\n\\bcorp-internal-host\\b\n", encoding="utf-8")
    extra_rules = sanitizer.load_extra_rules(extra_file)
    assert len(extra_rules) == 1
    assert sanitizer.scan_text("connect corp-internal-host", "doc.md", rules=extra_rules)


def test_sanitization_avoids_false_positives_and_respects_allowlist() -> None:
    clean_text = "\n".join(
        [
            "latency_ms = 10.52",
            "public_ip = 8.8.8.8",
            "non_rfc1918 = 172.32.0.1",
            "model_dir = /models/google/gemma-4-26B-A4B-it",
            "gold_dir = <BITLOOM_GOLD_DIR>",
            "allowed_example = " + "192." + "168.1.1  # sanitize: allow",
            "<!-- " + "lan-1-" + "99 sanitize: allow -->",
        ]
    )
    violations = sanitizer.scan_text(clean_text, "clean.md")
    assert violations == []


def test_sanitization_repo_is_clean() -> None:
    file_count, violations = sanitizer.scan_repo(_REPO_ROOT)
    assert file_count > 100
    assert violations == [], f"Sanitization violations found: {violations}"


# ---------------------------------------------------------------------------
# 2. CUDA 12.x / 13.x toolchain discovery & multi-SM architecture support
# ---------------------------------------------------------------------------


def test_detect_cuda_home_cu13_and_split_cu12(tmp_path: Path) -> None:
    # Unified CUDA 13 layout: nvidia/cu13
    site13 = tmp_path / "site13"
    (site13 / "nvidia" / "cu13" / "bin").mkdir(parents=True)
    (site13 / "nvidia" / "cu13" / "include").mkdir(parents=True)
    (site13 / "nvidia" / "cu13" / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
    (site13 / "nvidia" / "cu13" / "include" / "cuda_bf16.h").write_text("// ok\n", encoding="utf-8")

    found13 = detect_nvidia_cuda_home("13.0", search_roots=[site13])
    assert found13 == (site13 / "nvidia" / "cu13").resolve()

    # Split CUDA 12 pip layout: nvidia/cuda_nvcc + nvidia/cuda_runtime + sibling libs
    site12 = tmp_path / "site12"
    (site12 / "nvidia" / "cuda_nvcc" / "bin").mkdir(parents=True)
    (site12 / "nvidia" / "cuda_nvcc" / "include").mkdir(parents=True)
    (site12 / "nvidia" / "cuda_runtime" / "include").mkdir(parents=True)
    (site12 / "nvidia" / "cuda_runtime" / "lib").mkdir(parents=True)
    (site12 / "nvidia" / "cublas" / "include").mkdir(parents=True)
    (site12 / "nvidia" / "cusparse" / "include").mkdir(parents=True)
    (site12 / "nvidia" / "cuda_nvcc" / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
    (site12 / "nvidia" / "cuda_runtime" / "include" / "cuda_bf16.h").write_text(
        "// ok\n", encoding="utf-8"
    )
    (site12 / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12").write_bytes(b"ELF")

    found12 = detect_nvidia_cuda_home("12.4", search_roots=[site12])
    assert found12 == (site12 / "nvidia" / "cuda_nvcc").resolve()
    includes12 = collect_cuda_include_paths(found12)
    assert str((site12 / "nvidia" / "cuda_nvcc" / "include").resolve()) in includes12
    assert str((site12 / "nvidia" / "cuda_runtime" / "include").resolve()) in includes12
    assert str((site12 / "nvidia" / "cublas" / "include").resolve()) in includes12
    assert str((site12 / "nvidia" / "cusparse" / "include").resolve()) in includes12

    ldflags12 = _prepare_cudart_ldflags(found12, tmp_path / "build12")
    assert any(flag.startswith("-L") and "lib_shims" in flag for flag in ldflags12)
    assert any(
        flag == f"-Wl,-rpath,{(site12 / 'nvidia' / 'cuda_runtime' / 'lib').resolve()}"
        for flag in ldflags12
    )
    assert (tmp_path / "build12" / "lib_shims" / "libcudart.so").is_symlink()


def test_ensure_cuda_build_toolchain_clear_errors(tmp_path: Path) -> None:
    with mock.patch("bitloom_kernels.jit.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="nvidia-cuda-nvcc-cu12"):
            ensure_cuda_build_toolchain(None, torch_cuda_version="12.6")
        with pytest.raises(RuntimeError, match="nvidia-cuda-nvcc-cu13"):
            ensure_cuda_build_toolchain(None, torch_cuda_version="13.1")

    fake_cuda = tmp_path / "cuda"
    (fake_cuda / "bin").mkdir(parents=True)
    nvcc = fake_cuda / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")

    fake_py_bin = tmp_path / "venv" / "bin"
    fake_py_bin.mkdir(parents=True)
    fake_py = fake_py_bin / "python"
    fake_py.write_text("", encoding="utf-8")

    with (
        mock.patch("bitloom_kernels.jit.shutil.which", return_value=None),
        mock.patch("bitloom_kernels.jit.sys.executable", str(fake_py)),
    ):
        with pytest.raises(RuntimeError, match="pip install ninja"):
            ensure_cuda_build_toolchain(fake_cuda, torch_cuda_version="12.6")

    fake_ninja = fake_py_bin / "ninja"
    fake_ninja.write_text("#!/bin/sh\n", encoding="utf-8")
    with (
        mock.patch("bitloom_kernels.jit.shutil.which", return_value=None),
        mock.patch("bitloom_kernels.jit.sys.executable", str(fake_py)),
    ):
        found_nvcc, found_ninja = ensure_cuda_build_toolchain(fake_cuda, torch_cuda_version="12.6")
        assert found_nvcc == nvcc.resolve()
        assert found_ninja == fake_ninja.resolve()


def test_multi_sm_arch_specs_and_gencode_flags() -> None:
    multi = "sm_80;sm_86;sm_89;sm_90;sm_120"
    assert parse_arch_specs(multi) == [
        ("sm_80", "8.0"),
        ("sm_86", "8.6"),
        ("sm_89", "8.9"),
        ("sm_90", "9.0"),
        ("sm_120", "12.0"),
    ]
    assert _normalize_arch(multi) == ("sm_80_86_89_90_120", "8.0;8.6;8.9;9.0;12.0")
    assert build_gencode_flags(multi) == [
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=sm_90",
        "-gencode=arch=compute_120,code=sm_120",
    ]
    # Dotted, comma, whitespace, and trailing-separator deduplication
    assert _normalize_arch("8.6, 8.9, sm_86, 12.0;") == ("sm_86_89_120", "8.6;8.9;12.0")
    assert _normalize_arch("8.6 12.0") == ("sm_86_120", "8.6;12.0")

    with mock.patch.dict(os.environ, {"BITLOOM_CUDA_ARCH_LIST": "sm_86;sm_120"}):
        assert _normalize_arch(None) == ("sm_86_120", "8.6;12.0")


# ---------------------------------------------------------------------------
# 3. Zero heavy top-level imports & open-source compliance metadata
# ---------------------------------------------------------------------------


def test_top_level_zero_heavy_imports_in_fresh_subprocess() -> None:
    probe = (
        "import json, sys\n"
        "for pkg in ('core', 'packer', 'kernels', 'vllm-plugin'):\n"
        f"    sys.path.insert(0, str({str(_REPO_ROOT)!r} + '/packages/' + pkg + '/src'))\n"
        "import bitloom_core, bitloom_packer, bitloom_kernels, bitloom_vllm\n"
        "heavy = [m for m in ('torch', 'vllm', 'safetensors', 'transformers')\n"
        "         if m in sys.modules]\n"
        "print(json.dumps(heavy))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_open_source_compliance_files_and_metadata_present() -> None:
    assert (_REPO_ROOT / "LICENSE").is_file()
    assert "Apache License" in (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (_REPO_ROOT / "CONTRIBUTING.md").is_file()
    assert (_REPO_ROOT / "SECURITY.md").is_file()

    pyproject_paths = [
        _REPO_ROOT / "pyproject.toml",
        _REPO_ROOT / "packages/core/pyproject.toml",
        _REPO_ROOT / "packages/packer/pyproject.toml",
        _REPO_ROOT / "packages/kernels/pyproject.toml",
        _REPO_ROOT / "packages/vllm-plugin/pyproject.toml",
    ]
    for path in pyproject_paths:
        text = path.read_text(encoding="utf-8")
        assert 'license = { text = "Apache-2.0" }' in text, path
        assert 'readme = "README.md"' in text, path
        assert 'requires-python = ">=3.10"' in text, path
        assert "classifiers = [" in text, path
        assert "[project.urls]" in text, path
        assert (path.parent / "README.md").is_file(), f"Missing README.md next to {path}"
        assert importlib.util.find_spec("bitloom_core") is not None
