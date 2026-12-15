#!/usr/bin/env python3
"""Deterministic whitelist one-way exporter for BitLoom's Open-Core public repository.

Reads `release/public-manifest.json` (whitelist + explicit deny-list + required files),
copies only approved Apache-2.0 public assets into a clean staging directory (default:
`.local/public-release-staging/`), optionally initializes a zero-history orphan single-commit
Git repository (`--init-orphan-git`), and enforces 4 mandatory fail-fast release gates
(`--verify`):

  1. Zero proprietary CUDA/C++ kernel sources (0 `.cu` / `.cuh` / `.cpp` files, no `csrc/`).
  2. Zero internal governance or local files (`AGENTS.md`, `docs/current.md`,
     `docs/roadmap.md`, `docs/decision/`, `docs/reference/open-source-readiness.md`,
     `.local/`, `.repo-governance.json`, etc.) and 0 matches against `deny_list`.
  3. Full sanitization scan via `scripts/check_sanitization.py` overlaying machine-local
     `.local/sanitization-extra.txt` (0 violations).
  4. Isolated subprocess `pytest` inside the stripped `csrc/`-free export tree confirming
     100% green self-contained public tests without `packages/kernels/csrc/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST_RELPATH = Path("release/public-manifest.json")
DEFAULT_OUTPUT_RELPATH = Path(".local/public-release-staging")
DEFAULT_EXTRA_RULES_RELPATH = Path(".local/sanitization-extra.txt")
DEFAULT_COMMIT_MESSAGE = "BitLoom Open-Core public release"
DEFAULT_GIT_AUTHOR_NAME = "BitLoom Release Bot"
DEFAULT_GIT_AUTHOR_EMAIL = "release@bitloom.dev"

_WALK_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".local",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
    }
)


@dataclass(frozen=True)
class GateResult:
    """Structured outcome of one fail-fast Open-Core release verification gate."""

    gate_id: str
    passed: bool
    summary: str
    details: tuple[str, ...] = ()


def _compile_posix_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX path glob (supporting `**`, `*`, `?`) into an anchored regex.

    Works identically across Python 3.10–3.13 without relying on 3.13-only `full_match`.
    """
    norm = pattern.strip().lstrip("/")
    if not norm:
        return re.compile(r"^$")

    regex_parts: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                # Consume `**/` (zero or more path directories) or trailing `**`
                if i + 2 < n and norm[i + 2] == "/":
                    regex_parts.append("(?:.*/)?")
                    i += 3
                else:
                    regex_parts.append(".*")
                    i += 2
            else:
                regex_parts.append("[^/]*")
                i += 1
        elif ch == "?":
            regex_parts.append("[^/]")
            i += 1
        else:
            regex_parts.append(re.escape(ch))
            i += 1
    regex_parts.append("$")
    return re.compile("".join(regex_parts))


def match_manifest_pattern(rel_path: str, pattern: str) -> bool:
    """Return True if POSIX-normalized `rel_path` matches manifest glob `pattern`."""
    clean_path = rel_path.replace("\\", "/").lstrip("./")
    return _compile_posix_glob(pattern).match(clean_path) is not None


def load_public_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate `release/public-manifest.json`."""
    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Open-Core public manifest not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest JSON (expected object): {resolved}")
    if data.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported manifest schema_version {data.get('schema_version')!r} (expected 1)"
        )
    for key in ("whitelist", "deny_list"):
        entries = data.get(key)
        if (
            not isinstance(entries, list)
            or not entries
            or not all(isinstance(x, str) and x.strip() for x in entries)
        ):
            raise ValueError(f"Manifest field {key!r} must be a non-empty list of glob strings")
    return data


def list_source_files(repo_root: Path) -> list[str]:
    """Enumerate all tracked + untracked non-ignored POSIX relative paths in `repo_root`."""
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            check=True,
            capture_output=True,
        )
        raw = proc.stdout.decode("utf-8")
        entries = sorted({entry for entry in raw.split("\0") if entry})
        return [e for e in entries if (repo_root / e).is_file()]

    found: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if any(part in _WALK_SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        found.append(rel.as_posix())
    return found


def resolve_export_plan(
    repo_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically partition source files into included, denied, and unmatched sets."""
    source_files = list_source_files(repo_root)
    whitelist_res = [(_compile_posix_glob(p), p) for p in manifest["whitelist"]]
    deny_res = [(_compile_posix_glob(p), p) for p in manifest["deny_list"]]

    included: list[str] = []
    excluded_denied: list[str] = []
    excluded_unlisted: list[str] = []

    for rel_path in source_files:
        if any(rx.match(rel_path) for rx, _ in deny_res):
            excluded_denied.append(rel_path)
            continue
        if any(rx.match(rel_path) for rx, _ in whitelist_res):
            included.append(rel_path)
        else:
            excluded_unlisted.append(rel_path)

    included_set = set(included)
    required_files = [str(x) for x in manifest.get("required_files", [])]
    missing_required = [req for req in required_files if req not in included_set]
    if missing_required:
        raise RuntimeError(
            "Required public release file(s) missing from resolved export set: "
            + ", ".join(missing_required)
        )

    return {
        "repo_root": str(repo_root.resolve()),
        "total_source_files": len(source_files),
        "included_count": len(included),
        "excluded_denied_count": len(excluded_denied),
        "excluded_unlisted_count": len(excluded_unlisted),
        "included_files": included,
        "excluded_denied": excluded_denied,
        "excluded_unlisted": excluded_unlisted,
    }


def _is_plain_file_inside_repo(repo_root: Path, rel_path: str) -> bool:
    """Return True iff `rel_path` is a non-symlink regular file with no symlink parents."""
    resolved_repo = repo_root.resolve()
    cur = repo_root
    for part in Path(rel_path).parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    if not cur.is_file():
        return False
    return cur.resolve().is_relative_to(resolved_repo)


def _assert_safe_output_dir(repo_root: Path, output_dir: Path) -> None:
    resolved_repo = repo_root.resolve()
    resolved_out = output_dir.resolve()
    if resolved_out == resolved_repo:
        raise ValueError(f"Refusing to export into source repository root: {resolved_out}")
    if resolved_out == Path(resolved_out.anchor):
        raise ValueError(f"Refusing to export into filesystem root: {resolved_out}")
    if resolved_repo.is_relative_to(resolved_out):
        raise ValueError(f"Refusing to wipe directory containing source repository: {resolved_out}")
    if resolved_out.is_relative_to(resolved_repo) and not resolved_out.is_relative_to(
        resolved_repo / ".local"
    ):
        raise ValueError(
            f"Refusing to export into tracked subdirectory inside source repo: {resolved_out} "
            "(use a path outside the repo or under .local/)"
        )


def materialize_export(
    repo_root: Path,
    output_dir: Path,
    included_files: Sequence[str],
) -> Path:
    """Recreate `output_dir` cleanly and copy all `included_files` preserving file modes."""
    _assert_safe_output_dir(repo_root, output_dir)
    resolved_out = output_dir.resolve()
    if resolved_out.exists():
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    for rel_path in included_files:
        if not _is_plain_file_inside_repo(repo_root, rel_path):
            raise RuntimeError(
                f"Refusing to export symlink or out-of-repo source path: {rel_path!r}"
            )
        src = repo_root / rel_path
        dst = (resolved_out / rel_path).resolve()
        if not dst.is_relative_to(resolved_out):
            raise RuntimeError(f"Unsafe export destination outside output_dir: {rel_path!r}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst, follow_symlinks=False)

    return resolved_out


def init_orphan_git_repo(
    output_dir: Path,
    *,
    commit_message: str = DEFAULT_COMMIT_MESSAGE,
    branch: str = "main",
) -> str:
    """Initialize a fresh zero-history single-commit Git repository inside `output_dir`."""
    resolved_out = output_dir.resolve()
    git_dir = resolved_out / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir)

    git_env = os.environ.copy()
    git_env.update(
        {
            "GIT_AUTHOR_NAME": DEFAULT_GIT_AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": DEFAULT_GIT_AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME": DEFAULT_GIT_AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": DEFAULT_GIT_AUTHOR_EMAIL,
        }
    )

    subprocess.run(["git", "-C", str(resolved_out), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(resolved_out), "checkout", "--orphan", branch],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(resolved_out), "config", "user.name", DEFAULT_GIT_AUTHOR_NAME],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(resolved_out), "config", "user.email", DEFAULT_GIT_AUTHOR_EMAIL],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(resolved_out), "config", "commit.gpgsign", "false"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(resolved_out), "add", "-A"],
        check=True,
        capture_output=True,
        env=git_env,
    )
    subprocess.run(
        ["git", "-C", str(resolved_out), "commit", "--no-verify", "-m", commit_message],
        check=True,
        capture_output=True,
        env=git_env,
    )
    count_proc = subprocess.run(
        ["git", "-C", str(resolved_out), "rev-list", "--count", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    if count_proc.stdout.strip() != "1":
        count_val = count_proc.stdout.strip()
        raise RuntimeError(
            f"Expected single orphan commit in {resolved_out}, got count={count_val}"
        )
    sha_proc = subprocess.run(
        ["git", "-C", str(resolved_out), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return sha_proc.stdout.strip()


def _walk_exported_paths(output_dir: Path) -> tuple[list[str], list[str]]:
    """Return sorted `(rel_files, rel_dirs)` inside `output_dir`, skipping `.git/`."""
    rel_files: list[str] = []
    rel_dirs: list[str] = []
    for path in sorted(output_dir.rglob("*")):
        rel = path.relative_to(output_dir)
        if rel.parts and rel.parts[0] == ".git":
            continue
        rel_posix = rel.as_posix()
        if path.is_dir():
            rel_dirs.append(rel_posix)
        elif path.is_file() or path.is_symlink():
            rel_files.append(rel_posix)
    return rel_files, rel_dirs


def _resolve_pytest_command(
    source_repo: Path,
    pytest_bin: Path | None,
) -> tuple[list[str], str]:
    """Return `(pytest_cmd, python_executable)` for isolated Gate 4 execution."""
    if pytest_bin is not None:
        pb = pytest_bin.expanduser().resolve()
        py_cand = pb.parent / "python"
        py_exe = str(py_cand) if py_cand.is_file() else sys.executable
        return [str(pb)], py_exe

    venv_pytest = source_repo / ".venv" / "bin" / "pytest"
    if venv_pytest.is_file():
        venv_py = source_repo / ".venv" / "bin" / "python"
        return [str(venv_pytest)], str(venv_py if venv_py.is_file() else sys.executable)

    which_pytest = shutil.which("pytest")
    if which_pytest:
        py_cand = Path(which_pytest).parent / "python"
        return [which_pytest], str(py_cand if py_cand.is_file() else sys.executable)

    return [sys.executable, "-m", "pytest"], sys.executable


def _gate_zero_csrc_sources(
    output_dir: Path,
    manifest: dict[str, Any],
    rel_files: Sequence[str],
    rel_dirs: Sequence[str],
) -> GateResult:
    gates_cfg = manifest.get("gates", {})
    raw_exts = gates_cfg.get("forbidden_source_extensions", [".cu", ".cuh", ".cpp"])
    forbidden_exts = tuple(str(ext).lower() for ext in raw_exts)
    leaked: list[str] = []
    for rel in rel_files:
        if Path(rel).suffix.lower() in forbidden_exts:
            leaked.append(f"forbidden source file: {rel}")
    for rel_d in rel_dirs:
        if rel_d == "packages/kernels/csrc" or rel_d.startswith("packages/kernels/csrc/"):
            leaked.append(f"forbidden csrc directory: {rel_d}")

    if leaked:
        return GateResult(
            gate_id="gate_1_zero_csrc_sources",
            passed=False,
            summary=f"Found {len(leaked)} forbidden CUDA/C++ source artifact(s) in exported tree",
            details=tuple(leaked),
        )
    return GateResult(
        gate_id="gate_1_zero_csrc_sources",
        passed=True,
        summary=(
            f"0 forbidden source files ({', '.join(forbidden_exts)}) and no packages/kernels/csrc/ "
            f"across {len(rel_files)} exported files"
        ),
    )


def _gate_zero_internal_governance(
    output_dir: Path,
    manifest: dict[str, Any],
    rel_files: Sequence[str],
    rel_dirs: Sequence[str],
) -> GateResult:
    gates_cfg = manifest.get("gates", {})
    forbidden_gov = [
        str(p).strip().rstrip("/")
        for p in gates_cfg.get(
            "forbidden_governance_paths",
            [
                "AGENTS.md",
                "docs/current.md",
                "docs/roadmap.md",
                "docs/decision",
                "docs/reference/open-source-readiness.md",
                ".local",
                ".repo-governance.json",
                ".iteration-speed.json",
            ],
        )
    ]
    deny_res = [(_compile_posix_glob(p), p) for p in manifest["deny_list"]]
    violations: list[str] = []

    for rel in (*rel_files, *rel_dirs):
        for gov in forbidden_gov:
            if rel == gov or rel.startswith(f"{gov}/"):
                violations.append(f"forbidden governance path ({gov}): {rel}")
                break

    for rel in rel_files:
        for rx, pat in deny_res:
            if rx.match(rel):
                violations.append(f"deny_list match ({pat}): {rel}")
                break

    # If orphan git was initialized, also assert strictly 1 commit (zero private history).
    if (output_dir / ".git").exists():
        count_proc = subprocess.run(
            ["git", "-C", str(output_dir), "rev-list", "--count", "HEAD"],
            capture_output=True,
            text=True,
        )
        if count_proc.returncode != 0 or count_proc.stdout.strip() != "1":
            got = count_proc.stdout.strip()
            violations.append(f"orphan git history check failed (expected 1 commit, got {got!r})")

    if violations:
        return GateResult(
            gate_id="gate_2_zero_internal_governance",
            passed=False,
            summary=(
                f"Found {len(violations)} forbidden internal governance / deny-list violation(s)"
            ),
            details=tuple(violations),
        )
    return GateResult(
        gate_id="gate_2_zero_internal_governance",
        passed=True,
        summary="0 internal governance files and 0 deny-list matches in exported tree",
    )


def _gate_sanitization_clean(
    output_dir: Path,
    source_repo: Path,
    extra_rules_path: Path | None,
) -> GateResult:
    exported_script = output_dir / "scripts" / "check_sanitization.py"
    script_path = (
        exported_script
        if exported_script.is_file()
        else source_repo / "scripts" / "check_sanitization.py"
    )
    if not script_path.is_file():
        return GateResult(
            gate_id="gate_3_sanitization_clean",
            passed=False,
            summary=f"Sanitization script missing: {script_path}",
        )

    cmd = [sys.executable, str(script_path), "--repo", str(output_dir)]
    used_extra: str | None = None
    if extra_rules_path is not None and extra_rules_path.is_file():
        cmd.extend(["--extra-rules", str(extra_rules_path.resolve())])
        used_extra = str(extra_rules_path.resolve())

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_lines = tuple(
            line for line in (proc.stderr.splitlines() + proc.stdout.splitlines()) if line.strip()
        )
        return GateResult(
            gate_id="gate_3_sanitization_clean",
            passed=False,
            summary=f"Sanitization guard failed with exit code {proc.returncode}",
            details=err_lines,
        )
    extra_note = " (with local extra rules)" if used_extra else ""
    summary_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "clean"
    return GateResult(
        gate_id="gate_3_sanitization_clean",
        passed=True,
        summary=f"{summary_line}{extra_note}",
    )


def _gate_public_pytest_without_csrc(
    output_dir: Path,
    source_repo: Path,
    manifest: dict[str, Any],
    *,
    pytest_bin: Path | None = None,
    pytest_targets: Sequence[str] | None = None,
) -> GateResult:
    pytest_cmd, py_exe = _resolve_pytest_command(source_repo, pytest_bin)
    targets = (
        list(pytest_targets)
        if pytest_targets is not None
        else [str(t) for t in manifest.get("gates", {}).get("pytest_targets", ["tests"])]
    )

    pkg_src_dirs = [
        str((output_dir / "packages" / pkg / "src").resolve())
        for pkg in ("core", "packer", "kernels", "vllm-plugin")
    ]
    env = os.environ.copy()
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        [*pkg_src_dirs, *([existing_pypath] if existing_pypath else [])]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Prevent any accidental fallback to host/private csrc or prebuilt dirs.
    for key in ("BITLOOM_CSRC_DIR", "BITLOOM_PREBUILT_KERNELS_DIR", "BITLOOM_JIT_CACHE_DIR"):
        env.pop(key, None)

    # Pre-flight isolation check: confirm `bitloom_kernels` loads from `output_dir` with no csrc/.
    probe_code = (
        "import pathlib, bitloom_kernels.jit as jit\n"
        f"out = pathlib.Path({str(output_dir.resolve())!r}).resolve()\n"
        "jit_file = pathlib.Path(jit.__file__).resolve()\n"
        "assert jit_file.is_relative_to(out), f'Imported jit.py outside export tree: {jit_file}'\n"
        "csrc = jit.csrc_root_dir()\n"
        "assert not csrc.exists(), f'Unexpected csrc directory visible: {csrc}'\n"
    )
    probe_proc = subprocess.run(
        [py_exe, "-c", probe_code],
        cwd=str(output_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    if probe_proc.returncode != 0:
        details = tuple(
            line
            for line in (probe_proc.stderr.splitlines() + probe_proc.stdout.splitlines())
            if line.strip()
        )
        return GateResult(
            gate_id="gate_4_public_pytest_without_csrc",
            passed=False,
            summary="Exported package isolation pre-flight failed",
            details=details,
        )

    proc = subprocess.run(
        [*pytest_cmd, "-p", "no:cacheprovider", *targets],
        cwd=str(output_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        combined = [
            line for line in (proc.stdout.splitlines() + proc.stderr.splitlines()) if line.strip()
        ]
        return GateResult(
            gate_id="gate_4_public_pytest_without_csrc",
            passed=False,
            summary=f"Exported public pytest failed with exit code {proc.returncode}",
            details=tuple(combined[-40:]),
        )

    # If orphan git exists, confirm verification left zero untracked/modified files.
    if (output_dir / ".git").exists():
        status_proc = subprocess.run(
            ["git", "-C", str(output_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
        )
        dirty = [line for line in status_proc.stdout.splitlines() if line.strip()]
        if dirty:
            return GateResult(
                gate_id="gate_4_public_pytest_without_csrc",
                passed=False,
                summary="Orphan git working tree became dirty after pytest verification",
                details=tuple(dirty[:20]),
            )

    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "pytest passed"
    return GateResult(
        gate_id="gate_4_public_pytest_without_csrc",
        passed=True,
        summary=f"Isolated csrc-free pytest passed: {last_line}",
    )


def verify_exported_tree(
    output_dir: Path,
    *,
    source_repo: Path,
    manifest: dict[str, Any],
    extra_rules_path: Path | None = None,
    pytest_bin: Path | None = None,
    pytest_targets: Sequence[str] | None = None,
) -> list[GateResult]:
    """Run all 4 mandatory fail-fast release gates on `output_dir`."""
    resolved_out = output_dir.expanduser().resolve()
    if not resolved_out.is_dir():
        raise FileNotFoundError(f"Exported directory not found: {resolved_out}")

    rel_files, rel_dirs = _walk_exported_paths(resolved_out)
    results: list[GateResult] = []
    for gate in (
        _gate_zero_csrc_sources(resolved_out, manifest, rel_files, rel_dirs),
        _gate_zero_internal_governance(resolved_out, manifest, rel_files, rel_dirs),
        _gate_sanitization_clean(resolved_out, source_repo, extra_rules_path),
        _gate_public_pytest_without_csrc(
            resolved_out,
            source_repo,
            manifest,
            pytest_bin=pytest_bin,
            pytest_targets=pytest_targets,
        ),
    ):
        results.append(gate)
    return results


def export_public_repo(
    *,
    repo_root: Path,
    manifest_path: Path,
    output_dir: Path,
    init_orphan_git: bool = False,
    commit_message: str = DEFAULT_COMMIT_MESSAGE,
    verify: bool = False,
    dry_run: bool = False,
    extra_rules_path: Path | None = None,
    pytest_bin: Path | None = None,
    pytest_targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the deterministic Open-Core export pipeline and optional 4-gate verification."""
    resolved_repo = repo_root.expanduser().resolve()
    manifest = load_public_manifest(manifest_path)
    plan = resolve_export_plan(resolved_repo, manifest)

    effective_extra_rules = (
        extra_rules_path
        if extra_rules_path is not None
        else (resolved_repo / DEFAULT_EXTRA_RULES_RELPATH)
    )

    result: dict[str, Any] = {
        "schema_version": 1,
        "manifest": str(manifest_path.expanduser().resolve()),
        "output_dir": str(output_dir.expanduser().resolve()),
        "dry_run": dry_run,
        "init_orphan_git": init_orphan_git,
        "orphan_commit_sha": None,
        "plan": plan,
        "gates": [],
        "all_gates_passed": None,
    }

    if dry_run:
        if verify:
            raise ValueError("Cannot combine `--dry-run` with `--verify` (no output tree written)")
        return result

    materialized = materialize_export(resolved_repo, output_dir, plan["included_files"])
    result["output_dir"] = str(materialized)

    if init_orphan_git:
        result["orphan_commit_sha"] = init_orphan_git_repo(
            materialized, commit_message=commit_message
        )

    if verify:
        gate_results = verify_exported_tree(
            materialized,
            source_repo=resolved_repo,
            manifest=manifest,
            extra_rules_path=effective_extra_rules,
            pytest_bin=pytest_bin,
            pytest_targets=pytest_targets,
        )
        result["gates"] = [asdict(g) for g in gate_results]
        result["all_gates_passed"] = all(g.passed for g in gate_results)

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    default_repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Deterministically export BitLoom's Open-Core public repository using "
            "release/public-manifest.json and verify 4 fail-fast release gates."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=default_repo,
        help="Source repository root (default: repo containing this script).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to public manifest JSON (default: <repo>/{DEFAULT_MANIFEST_RELPATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Destination staging directory (default: <repo>/{DEFAULT_OUTPUT_RELPATH}).",
    )
    parser.add_argument(
        "--init-orphan-git",
        action="store_true",
        help="Initialize a fresh single-commit zero-history Git repository in `--output`.",
    )
    parser.add_argument(
        "--commit-message",
        default=DEFAULT_COMMIT_MESSAGE,
        help=f"Commit message for `--init-orphan-git` (default: {DEFAULT_COMMIT_MESSAGE!r}).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run all 4 mandatory fail-fast release gates on the exported tree.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute the deterministic export plan without writing to `--output`.",
    )
    parser.add_argument(
        "--extra-sanitization-rules",
        type=Path,
        default=None,
        help=(
            "Optional extra regex rule file for Gate 3 "
            f"(default: <repo>/{DEFAULT_EXTRA_RULES_RELPATH} if present)."
        ),
    )
    parser.add_argument(
        "--pytest-bin",
        type=Path,
        default=None,
        help="Optional explicit pytest executable for Gate 4.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON output on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = args.repo.expanduser().resolve()
    manifest_path = (
        args.manifest if args.manifest is not None else repo_root / DEFAULT_MANIFEST_RELPATH
    )
    output_dir = args.output if args.output is not None else repo_root / DEFAULT_OUTPUT_RELPATH

    try:
        result = export_public_repo(
            repo_root=repo_root,
            manifest_path=manifest_path,
            output_dir=output_dir,
            init_orphan_git=args.init_orphan_git,
            commit_message=args.commit_message,
            verify=args.verify,
            dry_run=args.dry_run,
            extra_rules_path=args.extra_sanitization_rules,
            pytest_bin=args.pytest_bin,
        )
    except Exception as exc:
        if args.emit_json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"[open-core-export] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.emit_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        plan = result["plan"]
        mode = "DRY-RUN" if args.dry_run else "EXPORTED"
        print(
            f"[open-core-export] {mode}: {plan['included_count']} included, "
            f"{plan['excluded_denied_count']} denied, "
            f"{plan['excluded_unlisted_count']} unlisted -> {result['output_dir']}"
        )
        if result["orphan_commit_sha"]:
            print(
                f"[open-core-export] ORPHAN-GIT: main @ {result['orphan_commit_sha'][:12]} "
                "(1 commit, zero private history)"
            )
        for gate in result["gates"]:
            status = "PASS" if gate["passed"] else "FAIL"
            stream = sys.stdout if gate["passed"] else sys.stderr
            print(f"  [{status}] {gate['gate_id']}: {gate['summary']}", file=stream)
            for detail in gate["details"]:
                print(f"         {detail}", file=stream)

    if args.verify and not result["all_gates_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
