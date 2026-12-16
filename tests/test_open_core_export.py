"""Pure-CPU tests for BitLoom's Open-Core manifest, clean exporter, 4 release gates,
and sanitized launch distribution bundle (`release/`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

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
import export_public_repo as exporter  # noqa: E402


def test_public_manifest_schema_and_hard_boundaries() -> None:
    manifest_path = _REPO_ROOT / "release" / "public-manifest.json"
    manifest = exporter.load_public_manifest(manifest_path)

    assert manifest["schema_version"] == 1
    assert manifest["public_license"] == "Apache-2.0"

    deny_set = set(manifest["deny_list"])
    for mandatory_deny in (
        "packages/kernels/csrc/**",
        "**/*.cu",
        "**/*.cuh",
        "**/*.cpp",
        "AGENTS.md",
        "docs/current.md",
        "docs/roadmap.md",
        "docs/decision/**",
        "docs/reference/open-source-readiness.md",
        ".local/**",
        ".repo-governance.json",
    ):
        assert mandatory_deny in deny_set, f"Missing mandatory deny rule: {mandatory_deny}"

    # Verify glob semantics work identically on root & nested paths across Python 3.10+.
    assert exporter.match_manifest_pattern("foo.cu", "**/*.cu")
    assert exporter.match_manifest_pattern("a/b/foo.cu", "**/*.cu")
    assert exporter.match_manifest_pattern(
        "packages/kernels/csrc/escape_int6/escape_int6_cuda.cu",
        "packages/kernels/csrc/**",
    )
    assert not exporter.match_manifest_pattern(
        "packages/kernels/src/bitloom_kernels/jit.py",
        "packages/kernels/csrc/**",
    )
    assert exporter.match_manifest_pattern(
        "packages/kernels/src/bitloom_kernels/jit.py",
        "packages/kernels/src/**",
    )
    assert exporter.match_manifest_pattern(
        "docs/decision/0004-thin-vllm-fork-and-gemma4-mtp2.md",
        "docs/decision/**",
    )

    # Every declared required file must exist in the current checkout.
    for req in manifest["required_files"]:
        assert (_REPO_ROOT / req).is_file(), f"Required public file missing: {req}"


def test_export_dry_run_cli_json_excludes_proprietary_assets() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "export_public_repo.py"),
            "--repo",
            str(_REPO_ROOT),
            "--dry-run",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    plan = payload["plan"]
    included = plan["included_files"]
    assert plan["included_count"] == len(included)
    assert plan["included_count"] > 100

    # Zero forbidden CUDA/C++ source files or internal governance docs in included set.
    for rel in included:
        assert Path(rel).suffix.lower() not in {".cu", ".cuh", ".cpp"}, f"Leaked source: {rel}"
        assert not rel.startswith("packages/kernels/csrc/")
        assert rel not in {
            "AGENTS.md",
            "docs/current.md",
            "docs/roadmap.md",
            "docs/reference/open-source-readiness.md",
            ".repo-governance.json",
            ".iteration-speed.json",
        }
        assert not rel.startswith("docs/decision/")
        assert not rel.startswith(".local/")

    # Key Open-Core deliverables must be present in the export plan.
    included_set = set(included)
    for expected in (
        "LICENSE",
        "README.md",
        "packages/core/src/bitloom_core/schema.py",
        "packages/packer/src/bitloom_packer/cli.py",
        "packages/kernels/src/bitloom_kernels/jit.py",
        "packages/vllm-plugin/src/bitloom_vllm/auto_kv.py",
        "docker/Dockerfile.vllm-bitloom",
        "docs/reference/open-core-release.md",
        "release/public-manifest.json",
        "release/MODEL_CARD_GEMMA4_26B_GOLD.md",
        "release/LAUNCH_VIDEO_SCRIPT.md",
        "scripts/check_sanitization.py",
        "scripts/export_public_repo.py",
    ):
        assert expected in included_set, f"Missing expected public file from plan: {expected}"

    # When run in the full private repository, confirm proprietary/governance files were denied.
    if (_REPO_ROOT / "packages" / "kernels" / "csrc").is_dir():
        denied_set = set(plan["excluded_denied"])
        for private_asset in (
            "packages/kernels/csrc/escape_int6/escape_int6_cuda.cu",
            "AGENTS.md",
            "docs/current.md",
            "docs/roadmap.md",
            "docs/decision/INDEX.md",
            "docs/reference/open-source-readiness.md",
            ".repo-governance.json",
        ):
            assert private_asset in denied_set, f"Expected private asset in denied: {private_asset}"


def test_export_materialize_orphan_git_four_gates_and_prebuilt_loader(tmp_path: Path) -> None:
    staging = tmp_path / "public-staging"
    result = exporter.export_public_repo(
        repo_root=_REPO_ROOT,
        manifest_path=_REPO_ROOT / "release" / "public-manifest.json",
        output_dir=staging,
        init_orphan_git=True,
        verify=True,
        # Run a representative fast subset covering core, auto_kv, docker/prebuilt loader,
        # and sanitization without recursing back into this test module.
        pytest_targets=[
            "tests/test_core_schema.py",
            "tests/test_auto_kv_sizing.py",
            "tests/test_docker_and_fatbin.py",
            "tests/test_sanitization_and_toolchain.py",
        ],
    )

    assert result["all_gates_passed"] is True, result["gates"]
    assert len(result["gates"]) == 4
    assert [g["gate_id"] for g in result["gates"]] == [
        "gate_1_zero_csrc_sources",
        "gate_2_zero_internal_governance",
        "gate_3_sanitization_clean",
        "gate_4_public_pytest_without_csrc",
    ]
    assert result["orphan_commit_sha"] and len(result["orphan_commit_sha"]) == 40
    assert not (staging / "packages" / "kernels" / "csrc").exists()

    # Verify strictly 1 commit (zero private history) and spotless working tree.
    cnt = subprocess.run(
        ["git", "-C", str(staging), "rev-list", "--count", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert cnt.stdout.strip() == "1"
    st = subprocess.run(
        ["git", "-C", str(staging), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert st.stdout.strip() == ""

    # Verify 0 broken relative Markdown links inside the exported public tree.
    md_link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken_links: list[str] = []
    for md_file in sorted(staging.rglob("*.md")):
        if ".git" in md_file.parts:
            continue
        for match in md_link_re.finditer(md_file.read_text(encoding="utf-8")):
            raw_target = match.group(1).strip().split("#")[0].split("?")[0]
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            target_path = (md_file.parent / raw_target).resolve()
            if not target_path.exists():
                broken_links.append(f"{md_file.relative_to(staging)} -> {raw_target}")
    assert broken_links == [], f"Broken relative Markdown links in public export: {broken_links}"

    # End-to-end check: inside the stripped `csrc/`-free tree, placing a prebuilt `.so`
    # under `bitloom_kernels/_prebuilt/` is automatically discovered by `jit.py`!
    prebuilt_dir = staging / "packages" / "kernels" / "src" / "bitloom_kernels" / "_prebuilt"
    prebuilt_dir.mkdir(parents=True)
    so_rel = "bitloom_escape_int6_sm_86_120/bitloom_escape_int6_sm_86_120.so"
    so_file = prebuilt_dir / so_rel
    so_file.parent.mkdir(parents=True)
    so_file.write_bytes(b"\x7fELF-prebuilt-test")
    (prebuilt_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "archs": ["sm_86", "sm_120"],
                "torch_version": "2.14.0+cu130",
                "cuda_version": "13.0",
                "extensions": {
                    "escape_int6": {
                        "so_relpath": so_rel,
                        "archs": ["sm_86", "sm_120"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str((staging / "packages" / p / "src").resolve())
        for p in ("core", "packer", "kernels", "vllm-plugin")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("BITLOOM_CSRC_DIR", "BITLOOM_PREBUILT_KERNELS_DIR", "BITLOOM_JIT_CACHE_DIR"):
        env.pop(k, None)

    probe = (
        "import pathlib, bitloom_kernels.jit as jit\n"
        f"out = pathlib.Path({str(staging.resolve())!r}).resolve()\n"
        "assert pathlib.Path(jit.__file__).resolve().is_relative_to(out)\n"
        "assert not jit.csrc_root_dir().exists()\n"
        "hit = jit.find_prebuilt_extension_so(\n"
        "    'escape_int6', target_arch='sm_120', source_dir=jit.csrc_escape_int6_dir(),\n"
        "    torch_version='2.14.0+cu130', cuda_version='13.0',\n"
        ")\n"
        f"assert hit == pathlib.Path({str(so_file.resolve())!r}).resolve(), hit\n"
    )
    subprocess.run([sys.executable, "-c", probe], cwd=str(staging), env=env, check=True)


def test_all_four_gates_fail_fast_on_injected_violations(tmp_path: Path) -> None:
    manifest = exporter.load_public_manifest(_REPO_ROOT / "release" / "public-manifest.json")
    staging = tmp_path / "staging-neg"
    exporter.export_public_repo(
        repo_root=_REPO_ROOT,
        manifest_path=_REPO_ROOT / "release" / "public-manifest.json",
        output_dir=staging,
        init_orphan_git=False,
        verify=False,
    )

    # Gate 1 negative: rogue `.cu` file triggers fail-fast.
    rogue_cu = staging / "packages" / "kernels" / "src" / "bitloom_kernels" / "leaked.cu"
    rogue_cu.write_text("__global__ void leaked() {}\n", encoding="utf-8")
    rel_files, rel_dirs = exporter._walk_exported_paths(staging)
    g1 = exporter._gate_zero_csrc_sources(staging, manifest, rel_files, rel_dirs)
    assert g1.passed is False
    assert any("leaked.cu" in d for d in g1.details)
    rogue_cu.unlink()

    # Gate 2 negative: internal governance files trigger fail-fast.
    rogue_agents = staging / "AGENTS.md"
    rogue_agents.write_text("# internal\n", encoding="utf-8")
    rogue_adr = staging / "docs" / "decision" / "0001-private.md"
    rogue_adr.parent.mkdir(parents=True, exist_ok=True)
    rogue_adr.write_text("# private adr\n", encoding="utf-8")
    rel_files, rel_dirs = exporter._walk_exported_paths(staging)
    g2 = exporter._gate_zero_internal_governance(staging, manifest, rel_files, rel_dirs)
    assert g2.passed is False
    assert any("AGENTS.md" in d for d in g2.details)
    assert any("docs/decision/0001-private.md" in d for d in g2.details)
    rogue_agents.unlink()
    shutil.rmtree(staging / "docs" / "decision")

    # Gate 3 negative: built-in private IP AND overlaid extra rules file both trigger fail-fast.
    rogue_leak = staging / "docs" / "reference" / "leaked_note.md"
    rogue_leak.write_text("host = " + "192." + "168.55.10\n", encoding="utf-8")
    g3_ip = exporter._gate_sanitization_clean(staging, _REPO_ROOT, extra_rules_path=None)
    assert g3_ip.passed is False

    extra_rules = tmp_path / "local-extra.txt"
    extra_rules.write_text("\\bsecret-corp-box-99\\b\n", encoding="utf-8")
    rogue_leak.write_text("ssh secret-corp-box-99\n", encoding="utf-8")
    g3_extra = exporter._gate_sanitization_clean(staging, _REPO_ROOT, extra_rules_path=extra_rules)
    assert g3_extra.passed is False
    rogue_leak.unlink()

    # Gate 4 negative: failing test inside stripped tree fails Gate 4.
    rogue_test = staging / "tests" / "test_forced_failure_sentinel.py"
    rogue_test.write_text(
        "def test_forced_failure() -> None:\n    assert False\n",
        encoding="utf-8",
    )
    g4 = exporter._gate_public_pytest_without_csrc(
        staging,
        _REPO_ROOT,
        manifest,
        pytest_targets=["tests/test_forced_failure_sentinel.py"],
    )
    assert g4.passed is False
    rogue_test.unlink()

    # Safety guard: refusing to wipe source repository itself or tracked subdirs inside it.
    with pytest.raises(ValueError, match="Refusing to export into source repository"):
        exporter._assert_safe_output_dir(_REPO_ROOT, _REPO_ROOT)
    with pytest.raises(ValueError, match="Refusing to export into tracked subdirectory"):
        exporter._assert_safe_output_dir(_REPO_ROOT, _REPO_ROOT / "docs")
    exporter._assert_safe_output_dir(_REPO_ROOT, _REPO_ROOT / ".local" / "public-staging-test")

    # Safety guard: refusing to dereference symlinks during materialize_export.
    fake_repo = tmp_path / "fake-repo"
    fake_repo.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret\n", encoding="utf-8")
    (fake_repo / "link.md").symlink_to(outside)
    with pytest.raises(RuntimeError, match="Refusing to export symlink"):
        exporter.materialize_export(fake_repo, tmp_path / "out-symlink", ["link.md"])


def test_release_docs_model_card_video_script_and_dockerfile_open_core_hygiene() -> None:
    open_core_doc = _REPO_ROOT / "docs" / "reference" / "open-core-release.md"
    model_card = _REPO_ROOT / "release" / "MODEL_CARD_GEMMA4_26B_GOLD.md"
    video_script = _REPO_ROOT / "release" / "LAUNCH_VIDEO_SCRIPT.md"
    dockerfile = _REPO_ROOT / "docker" / "Dockerfile.vllm-bitloom"

    for path in (open_core_doc, model_card, video_script, dockerfile):
        assert path.is_file(), f"Missing release deliverable: {path}"

    doc_text = open_core_doc.read_text(encoding="utf-8")
    for token in (
        "release/public-manifest.json",
        "BITLOOM_PREBUILT_KERNELS_DIR",
        "scripts/export_public_repo.py",
        "Apache-2.0",
        "packages/kernels/csrc",
    ):
        assert token in doc_text, f"Missing {token!r} in open-core-release.md"

    card_text = model_card.read_text(encoding="utf-8")
    for token in (
        "google/gemma-4-26B-A4B-it",
        "18.46 GB",
        "5.856 bpw",
        "21.2242",
        "+0.0044",
        "29/29",
        "303.68",
        "346.93",
        "301.79",
        "315,482",
        "439,296",
        "225.95",
        "VLLM_BITLOOM_AUTO_KV=fill",
        "bitloom/vllm-bitloom:v0.34.0",
    ):
        assert token in card_text, f"Missing {token!r} in MODEL_CARD_GEMMA4_26B_GOLD.md"

    script_text = video_script.read_text(encoding="utf-8")
    for token in (
        "346.93",
        "301.79",
        "98.0%",
        "code_lru",
        "29/29",
        "315,482",
        "439,296",
        "225.95",
        "935.7",
        "docker run",
    ):
        assert token in script_text, f"Missing {token!r} in LAUNCH_VIDEO_SCRIPT.md"

    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "Open-Core" in docker_text
    assert "ghcr.io/zji996/vllm-bitloom:v0.35.0" in docker_text
    assert "chmod 1777 /var/run/bitloom-locks" in docker_text

    # Zero sanitization violations across all new/updated W054 deliverables.
    files_to_scan = [
        "release/public-manifest.json",
        "release/MODEL_CARD_GEMMA4_26B_GOLD.md",
        "release/LAUNCH_VIDEO_SCRIPT.md",
        "docs/reference/open-core-release.md",
        "scripts/export_public_repo.py",
        "scripts/check_sanitization.py",
        "docker/Dockerfile.vllm-bitloom",
        "docker/README.md",
        "README.md",
        "tests/test_open_core_export.py",
    ]
    _, violations = sanitizer.scan_repo(_REPO_ROOT, rel_paths=files_to_scan)
    assert violations == [], f"Sanitization violations found: {violations}"
