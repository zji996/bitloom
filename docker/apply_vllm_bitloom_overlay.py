#!/usr/bin/env python3
"""Apply and verify the pure-Python `vllm-bitloom` surgical overlay.

Enforces ADR-0004 structural boundaries (zero C++/CUDA changes, pure Python only)
and asserts the target `vllm` installation matches the expected base version
(`0.35.0`) before patching or verifying.

Zero external binary dependencies (`patch` / `git` are NOT required at runtime or
inside Docker containers): unified diff application (both modified and newly
added pure-Python files) and SHA-256 verification are implemented in
standard-library Python.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_VLLM_VERSION = "0.35.0"
DEFAULT_PATCH_PATH = Path(__file__).resolve().parent / "patches" / "vllm-bitloom-v0.35.0.patch"
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "patches" / "vllm-bitloom-manifest.json"
SENTINEL_FILENAME = "_bitloom_overlay.json"

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_VERSION_ASSIGN_RE = re.compile(
    r"""^\s*(?:__version__\s*=\s*)?(?:__version__|version)\s*(?::\s*[^=\n]+)?=\s*['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_BASE_RELEASE_RE = re.compile(r"^\s*(\d+\.\d+\.\d+)(?:[.+_-]|$)")

# Minimal high-signal surgical markers checked on top of SHA-256 verification.
SURGICAL_MARKERS: dict[str, tuple[str, ...]] = {
    "vllm/model_executor/layers/quantization/__init__.py": ('"bitloom"', "BitLoomQuantConfig"),
    "vllm/model_executor/layers/logits_processor.py": ('getattr(lm_head, "weight", None) is None',),
    "vllm/model_executor/layers/vocab_parallel_embedding.py": ("def get_weight_or_dequantize",),
    "vllm/model_executor/models/registry.py": (
        "Qwen4MoeForCausalLM",
        "SenseNovaLoopForConditionalGeneration",
    ),
    "vllm/model_executor/models/sensenova_loop.py": (
        "SenseNovaLoopForConditionalGeneration",
        "SupportsEagle3",
        "FINAL_POSTNORM_AUX_LAYER",
    ),
    "vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py": ("final_postnorm",),
    "vllm/v1/worker/gpu/sample/prompt_logprob.py": ("_resolve_prompt_logprob_chunk_size",),
    "vllm/v1/worker/extensible_kv_cache.py": ("auto_kv",),
    "vllm/v1/worker/gpu_worker.py": ("_acquire_auto_kv_lock", "get_auto_kv_config"),
}


@dataclass(frozen=True)
class DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FilePatch:
    rel_path: str
    hunks: tuple[DiffHunk, ...]
    is_new_file: bool = False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def validate_overlay_relpath(rel_path: str) -> str:
    """Enforce ADR-0004 pure-Python boundary and prevent path traversal."""
    normalized = rel_path.replace("\\", "/").strip()
    if normalized.startswith("/") or ".." in normalized.split("/"):
        raise ValueError(f"Unsafe overlay path (must be relative under vllm/): {rel_path!r}")
    if not normalized.startswith("vllm/"):
        raise ValueError(f"Overlay path must live under `vllm/`: {rel_path!r}")
    if not normalized.endswith(".py"):
        raise ValueError(
            f"ADR-0004 violation: thin fork overlay only permits `.py` files, got {rel_path!r}"
        )
    return normalized


def normalize_base_version(version_str: str) -> str:
    """Extract the `major.minor.patch` base release from a PEP 440 version string."""
    m = _BASE_RELEASE_RE.match(version_str.strip())
    if not m:
        raise ValueError(f"Unable to parse vLLM version string: {version_str!r}")
    return m.group(1)


def discover_vllm_package_dir(explicit_dir: Path | None = None) -> Path:
    """Locate the installed `vllm` package directory without importing CUDA/torch."""
    if explicit_dir is not None:
        p = explicit_dir.expanduser().resolve()
        if (p / "vllm" / "__init__.py").is_file():
            return (p / "vllm").resolve()
        if (p / "__init__.py").is_file() and p.name == "vllm":
            return p
        raise FileNotFoundError(
            f"Could not locate `vllm/__init__.py` under provided --vllm-dir={explicit_dir}"
        )

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "Could not find installed `vllm` package on sys.path. "
            "Pass `--vllm-dir /path/to/site-packages/vllm` explicitly."
        )
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def detect_installed_vllm_version(vllm_pkg_dir: Path) -> str:
    """Read the installed `vllm` version without executing `vllm/__init__.py`."""
    version_file = vllm_pkg_dir / "_version.py"
    if version_file.is_file():
        text = version_file.read_text(encoding="utf-8")
        m = _VERSION_ASSIGN_RE.search(text)
        if m:
            return m.group(1)

    # Restrict metadata lookup strictly to the target package's parent directory
    # so explicit `--vllm-dir` never falls back to an unrelated host interpreter vllm.
    for dist in importlib.metadata.distributions(path=[str(vllm_pkg_dir.parent)]):
        name = (dist.metadata.get("Name") or "").strip().lower()
        if name == "vllm" and dist.version:
            return dist.version

    raise RuntimeError(
        f"Unable to determine vLLM version from {version_file} "
        f"or metadata in {vllm_pkg_dir.parent}."
    )


def assert_vllm_version(
    vllm_pkg_dir: Path,
    *,
    expected_version: str = EXPECTED_VLLM_VERSION,
    allow_mismatch: bool = False,
) -> str:
    """Assert installed `vllm` matches `expected_version` (major.minor.patch)."""
    installed = detect_installed_vllm_version(vllm_pkg_dir)
    if not allow_mismatch:
        installed_base = normalize_base_version(installed)
        expected_base = normalize_base_version(expected_version)
        if installed_base != expected_base:
            raise RuntimeError(
                f"vLLM version mismatch: installed vLLM is {installed!r} "
                f"(base {installed_base}), but BitLoom thin-fork overlay requires "
                f"vLLM {expected_version!r} (base {expected_base}). Refusing to patch "
                "an incompatible vLLM tree."
            )
    return installed


def parse_unified_diff(patch_text: str) -> list[FilePatch]:
    """Parse a standard `git diff` unified patch into validated `FilePatch` objects."""
    lines = patch_text.splitlines(keepends=True)
    patches: list[FilePatch] = []
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        if not line.startswith("diff --git "):
            idx += 1
            continue

        parts = line.strip().split()
        if len(parts) < 4 or not parts[2].startswith("a/") or not parts[3].startswith("b/"):
            raise ValueError(f"Malformed diff header at line {idx + 1}: {line!r}")
        rel_path = validate_overlay_relpath(parts[3][2:])
        idx += 1

        # Scan file metadata headers (`new file mode`, `index`, `---`, `+++`, mode lines).
        is_new_file = False
        while idx < total and not lines[idx].startswith(("@@ ", "diff --git ")):
            meta_line = lines[idx].strip()
            if meta_line.startswith("new file mode ") or meta_line == "--- /dev/null":
                is_new_file = True
            idx += 1

        hunks: list[DiffHunk] = []
        while idx < total and lines[idx].startswith("@@ "):
            header = lines[idx]
            m = _HUNK_HEADER_RE.match(header)
            if not m:
                raise ValueError(f"Malformed hunk header in {rel_path}: {header!r}")
            old_start = int(m.group("old_start"))
            old_count = int(m.group("old_count")) if m.group("old_count") is not None else 1
            new_start = int(m.group("new_start"))
            new_count = int(m.group("new_count")) if m.group("new_count") is not None else 1
            idx += 1

            hunk_lines: list[str] = []
            while idx < total and not lines[idx].startswith(("@@ ", "diff --git ")):
                cur = lines[idx]
                if cur.startswith((" ", "+", "-", "\\")):
                    hunk_lines.append(cur)
                else:
                    raise ValueError(f"Unexpected diff line in {rel_path}: {cur!r}")
                idx += 1

            hunks.append(
                DiffHunk(
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    lines=tuple(hunk_lines),
                )
            )

        if not hunks:
            raise ValueError(f"File patch for {rel_path!r} contains no hunks.")
        patches.append(FilePatch(rel_path=rel_path, hunks=tuple(hunks), is_new_file=is_new_file))

    if not patches:
        raise ValueError("Patch contains no file diffs.")
    return patches


def apply_file_patch_text(original_text: str, file_patch: FilePatch) -> str:
    """Apply all hunks of `file_patch` strictly to `original_text`."""
    orig_lines = original_text.splitlines(keepends=True)
    out_lines: list[str] = []
    orig_idx = 0  # 0-based index into orig_lines

    for hunk_num, hunk in enumerate(file_patch.hunks, start=1):
        target_start = max(hunk.old_start - 1, 0)
        if target_start < orig_idx or target_start > len(orig_lines):
            raise RuntimeError(
                f"Hunk #{hunk_num} in {file_patch.rel_path} out of range: "
                f"start={hunk.old_start}, cursor={orig_idx + 1}, lines={len(orig_lines)}"
            )
        out_lines.extend(orig_lines[orig_idx:target_start])
        orig_idx = target_start

        hunk_idx = 0
        hunk_len = len(hunk.lines)
        while hunk_idx < hunk_len:
            raw = hunk.lines[hunk_idx]
            prefix = raw[0]
            content = raw[1:]
            next_is_no_nl = hunk_idx + 1 < hunk_len and hunk.lines[hunk_idx + 1].startswith("\\")
            if next_is_no_nl and content.endswith("\n"):
                content = content[:-1]

            if prefix == " ":
                if orig_idx >= len(orig_lines) or orig_lines[orig_idx] != content:
                    actual = orig_lines[orig_idx] if orig_idx < len(orig_lines) else "<EOF>"
                    raise RuntimeError(
                        f"Context mismatch in {file_patch.rel_path} hunk #{hunk_num} "
                        f"(line {orig_idx + 1}): expected {content!r}, got {actual!r}"
                    )
                out_lines.append(orig_lines[orig_idx])
                orig_idx += 1
            elif prefix == "-":
                if orig_idx >= len(orig_lines) or orig_lines[orig_idx] != content:
                    actual = orig_lines[orig_idx] if orig_idx < len(orig_lines) else "<EOF>"
                    raise RuntimeError(
                        f"Delete mismatch in {file_patch.rel_path} hunk #{hunk_num} "
                        f"(line {orig_idx + 1}): expected {content!r}, got {actual!r}"
                    )
                orig_idx += 1
            elif prefix == "+":
                out_lines.append(content)
            elif prefix == "\\":
                pass
            hunk_idx += 1

    out_lines.extend(orig_lines[orig_idx:])
    return "".join(out_lines)


def _check_already_applied(current_text: str, file_patch: FilePatch) -> bool:
    """Return True if reversing `file_patch` against `current_text` succeeds cleanly."""
    if file_patch.is_new_file:
        try:
            return current_text == apply_file_patch_text("", file_patch)
        except RuntimeError:
            return False
    reversed_hunks: list[DiffHunk] = []
    for hunk in file_patch.hunks:
        rev_lines: list[str] = []
        for raw in hunk.lines:
            if raw.startswith("+"):
                rev_lines.append("-" + raw[1:])
            elif raw.startswith("-"):
                rev_lines.append("+" + raw[1:])
            else:
                rev_lines.append(raw)
        reversed_hunks.append(
            DiffHunk(
                old_start=hunk.new_start,
                old_count=hunk.new_count,
                new_start=hunk.old_start,
                new_count=hunk.old_count,
                lines=tuple(rev_lines),
            )
        )
    rev_patch = FilePatch(rel_path=file_patch.rel_path, hunks=tuple(reversed_hunks))
    try:
        apply_file_patch_text(current_text, rev_patch)
        return True
    except RuntimeError:
        return False


def load_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid overlay manifest format in {manifest_path}")
    return data


def _resolve_target_file(vllm_pkg_dir: Path, rel_path: str) -> Path:
    validated = validate_overlay_relpath(rel_path)
    subpath = validated.removeprefix("vllm/")
    return (vllm_pkg_dir / subpath).resolve()


def apply_overlay(
    *,
    vllm_pkg_dir: Path,
    patch_path: Path = DEFAULT_PATCH_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    overlay_dir: Path | None = None,
    expected_version: str = EXPECTED_VLLM_VERSION,
    allow_version_mismatch: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply the `vllm-bitloom` pure-Python surgical overlay to `vllm_pkg_dir`."""
    installed_version = assert_vllm_version(
        vllm_pkg_dir,
        expected_version=expected_version,
        allow_mismatch=allow_version_mismatch,
    )
    manifest = load_manifest(manifest_path)
    manifest_files: dict[str, dict[str, Any]] = {}
    if manifest and isinstance(manifest.get("files"), list):
        for entry in manifest["files"]:
            manifest_files[entry["path"]] = entry

    results: list[dict[str, Any]] = []

    if overlay_dir is not None:
        src_root = overlay_dir.expanduser().resolve()
        if not manifest_files:
            raise RuntimeError(
                f"--overlay-dir requires a manifest at {manifest_path} to enforce the "
                "allowlisted surgical file set."
            )
        for rel_path in sorted(manifest_files):
            validate_overlay_relpath(rel_path)
            src_file = (src_root / rel_path).resolve()
            if not src_file.is_file():
                raise FileNotFoundError(f"Missing overlay file in --overlay-dir: {src_file}")
            dst_file = _resolve_target_file(vllm_pkg_dir, rel_path)
            src_bytes = src_file.read_bytes()
            ast.parse(src_bytes.decode("utf-8"), filename=rel_path)
            already = dst_file.is_file() and _sha256_bytes(dst_file.read_bytes()) == _sha256_bytes(
                src_bytes
            )
            if not dry_run and not already:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_file, dst_file)
            results.append(
                {
                    "path": rel_path,
                    "status": "already_applied"
                    if already
                    else ("would_copy" if dry_run else "copied"),
                    "sha256": _sha256_bytes(src_bytes),
                }
            )
    else:
        if not patch_path.is_file():
            raise FileNotFoundError(f"vllm-bitloom patch file not found: {patch_path}")
        file_patches = parse_unified_diff(patch_path.read_text(encoding="utf-8"))

        # Stage all patched outputs in memory before touching disk so failures are atomic.
        staged: list[tuple[str, Path, bytes, str]] = []
        for fp in file_patches:
            dst_file = _resolve_target_file(vllm_pkg_dir, fp.rel_path)
            expected_entry = manifest_files.get(fp.rel_path)

            if fp.is_new_file:
                if dst_file.is_file():
                    current_bytes = dst_file.read_bytes()
                    current_sha = _sha256_bytes(current_bytes)
                    if expected_entry and expected_entry.get("patched_sha256") == current_sha:
                        staged.append((fp.rel_path, dst_file, current_bytes, "already_applied"))
                        continue
                    current_text = current_bytes.decode("utf-8")
                    if _check_already_applied(current_text, fp):
                        staged.append((fp.rel_path, dst_file, current_bytes, "already_applied"))
                        continue
                    raise FileExistsError(
                        f"New overlay target already exists with unexpected content: {dst_file}"
                    )
                patched_text = apply_file_patch_text("", fp)
                ast.parse(patched_text, filename=fp.rel_path)
                patched_bytes = patched_text.encode("utf-8")
                if expected_entry and expected_entry.get("patched_sha256"):
                    actual_sha = _sha256_bytes(patched_bytes)
                    if actual_sha != expected_entry["patched_sha256"]:
                        raise RuntimeError(
                            f"Post-create SHA-256 mismatch for {fp.rel_path}: "
                            f"got {actual_sha}, expected {expected_entry['patched_sha256']}"
                        )
                staged.append(
                    (
                        fp.rel_path,
                        dst_file,
                        patched_bytes,
                        "would_create" if dry_run else "created",
                    )
                )
                continue

            if not dst_file.is_file():
                raise FileNotFoundError(
                    f"Target vLLM file not found: {dst_file} (expected for {fp.rel_path})"
                )
            current_bytes = dst_file.read_bytes()
            current_sha = _sha256_bytes(current_bytes)
            if expected_entry and expected_entry.get("patched_sha256") == current_sha:
                staged.append((fp.rel_path, dst_file, current_bytes, "already_applied"))
                continue

            current_text = current_bytes.decode("utf-8")
            try:
                patched_text = apply_file_patch_text(current_text, fp)
            except RuntimeError:
                if _check_already_applied(current_text, fp):
                    staged.append((fp.rel_path, dst_file, current_bytes, "already_applied"))
                    continue
                raise

            ast.parse(patched_text, filename=fp.rel_path)
            patched_bytes = patched_text.encode("utf-8")
            if expected_entry and expected_entry.get("patched_sha256"):
                actual_sha = _sha256_bytes(patched_bytes)
                if actual_sha != expected_entry["patched_sha256"]:
                    raise RuntimeError(
                        f"Post-patch SHA-256 mismatch for {fp.rel_path}: "
                        f"got {actual_sha}, expected {expected_entry['patched_sha256']}"
                    )
            staged.append(
                (fp.rel_path, dst_file, patched_bytes, "would_patch" if dry_run else "patched")
            )

        for rel_path, dst_file, content_bytes, status in staged:
            if not dry_run and status in ("patched", "created"):
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = dst_file.with_suffix(dst_file.suffix + ".bitloom.tmp")
                tmp_path.write_bytes(content_bytes)
                os.replace(tmp_path, dst_file)
            results.append(
                {
                    "path": rel_path,
                    "status": status,
                    "sha256": _sha256_bytes(content_bytes),
                }
            )

    summary: dict[str, Any] = {
        "vllm_dir": str(vllm_pkg_dir),
        "installed_vllm_version": installed_version,
        "expected_vllm_version": expected_version,
        "file_count": len(results),
        "dry_run": dry_run,
        "files": results,
    }

    if not dry_run:
        sentinel = vllm_pkg_dir / SENTINEL_FILENAME
        sentinel.write_text(
            json.dumps(
                {
                    "expected_vllm_version": expected_version,
                    "installed_vllm_version": installed_version,
                    "file_count": len(results),
                    "files": {item["path"]: item["sha256"] for item in results},
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return summary


def verify_overlay(
    *,
    vllm_pkg_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_version: str = EXPECTED_VLLM_VERSION,
    allow_version_mismatch: bool = False,
    strict_sha256: bool = True,
) -> dict[str, Any]:
    """Verify vLLM version assertion, Python syntax, markers, and patched file checksums."""
    installed_version = assert_vllm_version(
        vllm_pkg_dir,
        expected_version=expected_version,
        allow_mismatch=allow_version_mismatch,
    )
    manifest = load_manifest(manifest_path)
    if manifest is None or not isinstance(manifest.get("files"), list):
        raise FileNotFoundError(f"Overlay manifest missing or invalid: {manifest_path}")

    verified: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        rel_path = validate_overlay_relpath(entry["path"])
        dst_file = _resolve_target_file(vllm_pkg_dir, rel_path)
        if not dst_file.is_file():
            raise FileNotFoundError(f"Missing overlaid vLLM file: {dst_file}")
        raw = dst_file.read_bytes()
        text = raw.decode("utf-8")
        ast.parse(text, filename=rel_path)

        actual_sha = _sha256_bytes(raw)
        expected_sha = entry.get("patched_sha256")
        if strict_sha256 and expected_sha and actual_sha != expected_sha:
            raise RuntimeError(
                f"Overlay integrity check failed for {rel_path}: "
                f"sha256={actual_sha}, expected={expected_sha}"
            )

        for marker in SURGICAL_MARKERS.get(rel_path, ()):
            if marker not in text:
                raise RuntimeError(
                    f"Overlay marker {marker!r} not found in {rel_path}; "
                    "vllm-bitloom overlay appears incomplete."
                )

        verified.append({"path": rel_path, "sha256": actual_sha, "ok": True})

    return {
        "vllm_dir": str(vllm_pkg_dir),
        "installed_vllm_version": installed_version,
        "expected_vllm_version": expected_version,
        "file_count": len(verified),
        "verified": True,
        "files": verified,
    }


def sync_from_fork_repo(
    *,
    fork_repo: Path,
    base_ref: str = f"v{EXPECTED_VLLM_VERSION}",
    head_ref: str = "HEAD",
    patch_path: Path = DEFAULT_PATCH_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Regenerate the checked-in patch & manifest from a local `vllm-bitloom` Git checkout."""
    repo = fork_repo.expanduser().resolve()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Not a git repository: {repo}")

    numstat = subprocess.run(
        ["git", "-C", str(repo), "diff", "--numstat", f"{base_ref}..{head_ref}", "--", "vllm/"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    diff_text = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--no-ext-diff",
            f"{base_ref}..{head_ref}",
            "--",
            "vllm/",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    if not diff_text.strip():
        raise RuntimeError(f"No diff found between {base_ref} and {head_ref} under vllm/.")

    # Validate the generated diff parses cleanly and obeys ADR-0004 pure-Python rules.
    parse_unified_diff(diff_text)

    head_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short=7", head_ref],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    files_meta: list[dict[str, Any]] = []
    total_added = 0
    total_removed = 0
    for line in numstat.splitlines():
        if not line.strip():
            continue
        add_s, rem_s, rel_path = line.split("\t", 2)
        validated = validate_overlay_relpath(rel_path)
        added = int(add_s)
        removed = int(rem_s)
        total_added += added
        total_removed += removed

        base_proc = subprocess.run(
            ["git", "-C", str(repo), "show", f"{base_ref}:{validated}"],
            check=False,
            capture_output=True,
        )
        is_new_file = base_proc.returncode != 0
        base_sha = None if is_new_file else _sha256_bytes(base_proc.stdout)
        patched_bytes = subprocess.run(
            ["git", "-C", str(repo), "show", f"{head_ref}:{validated}"],
            check=True,
            capture_output=True,
        ).stdout
        entry_meta: dict[str, Any] = {
            "path": validated,
            "added_lines": added,
            "removed_lines": removed,
            "base_sha256": base_sha,
            "patched_sha256": _sha256_bytes(patched_bytes),
        }
        if is_new_file:
            entry_meta["is_new_file"] = True
        files_meta.append(entry_meta)

    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(diff_text, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "base_vllm_version": EXPECTED_VLLM_VERSION,
        "base_ref": base_ref,
        "fork_commit_short": head_sha,
        "patch_file": patch_path.name,
        "patch_sha256": _sha256_bytes(diff_text.encode("utf-8")),
        "file_count": len(files_meta),
        "total_added_lines": total_added,
        "total_removed_lines": total_removed,
        "files": files_meta,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply, verify, or sync the pure-Python `vllm-bitloom` surgical overlay "
            f"(with strict vLLM {EXPECTED_VLLM_VERSION} version assertion)."
        )
    )
    parser.add_argument(
        "--vllm-dir",
        type=Path,
        default=None,
        help="Path to installed `vllm` package directory (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--expected-version",
        default=EXPECTED_VLLM_VERSION,
        help=f"Required upstream vLLM base version (default: {EXPECTED_VLLM_VERSION!r}).",
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Bypass the strict vLLM version assertion (not recommended).",
    )
    parser.add_argument(
        "--patch",
        type=Path,
        default=DEFAULT_PATCH_PATH,
        help=f"Unified diff patch file (default: {DEFAULT_PATCH_PATH.name}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Overlay manifest JSON file (default: {DEFAULT_MANIFEST_PATH.name}).",
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=None,
        help="Optional local `vllm-bitloom` tree to copy the allowlisted `.py` files from.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the overlay to the installed vLLM package.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify installed vLLM version, markers, syntax, and SHA-256 integrity.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check version and patch applicability without modifying files on disk.",
    )
    parser.add_argument(
        "--sync-from",
        type=Path,
        default=None,
        help="Developer helper: regenerate patch + manifest from a local `vllm-bitloom` git repo.",
    )
    parser.add_argument(
        "--base-ref",
        default=f"v{EXPECTED_VLLM_VERSION}",
        help=f"Upstream git tag/ref used with --sync-from (default: v{EXPECTED_VLLM_VERSION}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print structured JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.sync_from is not None:
        manifest = sync_from_fork_repo(
            fork_repo=args.sync_from,
            base_ref=args.base_ref,
            patch_path=args.patch,
            manifest_path=args.manifest,
        )
        if args.emit_json:
            print(json.dumps(manifest, indent=2))
        else:
            print(
                f"[vllm-bitloom-overlay] SYNCED {manifest['file_count']} files "
                f"(+{manifest['total_added_lines']}/-{manifest['total_removed_lines']}) "
                f"commit={manifest['fork_commit_short']}"
            )
        return 0

    do_apply = args.apply or args.dry_run or (not args.verify)
    do_verify = args.verify and not args.dry_run
    vllm_pkg_dir = discover_vllm_package_dir(args.vllm_dir)

    output: dict[str, Any] = {}
    if do_apply:
        output["apply"] = apply_overlay(
            vllm_pkg_dir=vllm_pkg_dir,
            patch_path=args.patch,
            manifest_path=args.manifest,
            overlay_dir=args.overlay_dir,
            expected_version=args.expected_version,
            allow_version_mismatch=args.allow_version_mismatch,
            dry_run=args.dry_run,
        )
    if do_verify:
        output["verify"] = verify_overlay(
            vllm_pkg_dir=vllm_pkg_dir,
            manifest_path=args.manifest,
            expected_version=args.expected_version,
            allow_version_mismatch=args.allow_version_mismatch,
        )

    if args.emit_json:
        print(json.dumps(output, indent=2))
    else:
        if "apply" in output:
            res = output["apply"]
            mode = "DRY-RUN" if res["dry_run"] else "APPLIED"
            print(
                f"[vllm-bitloom-overlay] {mode} vLLM={res['installed_vllm_version']} "
                f"({res['file_count']} pure-Python surgical files)"
            )
        if "verify" in output:
            res = output["verify"]
            print(
                f"[vllm-bitloom-overlay] VERIFIED vLLM={res['installed_vllm_version']} "
                f"({res['file_count']} files OK)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
