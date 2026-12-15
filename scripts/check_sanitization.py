#!/usr/bin/env python3
"""Zero-dependency repository sanitization guard for BitLoom.

Scans all tracked and untracked non-ignored text files
(`git ls-files --cached --others --exclude-standard -z`) for internal IP
addresses, personal paths, internal hostnames, local virtualenvs, and
credential-like tokens. Lines explicitly marked with `sanitize: allow` (e.g.
`# sanitize: allow` or `<!-- sanitize: allow -->`) are exempted for non-secret
rules; `secret-token` requires explicit `sanitize: allow[secret-token]`.

Optional machine-local extra regex rules (one pattern per line, `#` comments
ignored) are loaded from `<repo>/.local/sanitization-extra.txt` when present so
organization-specific hostnames or handles never need to be stored in public Git.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ALLOW_MARKER = "sanitize: allow"
EXTRA_RULES_RELPATH = Path(".local/sanitization-extra.txt")
_LOCKFILE_VERSION_LINE_RE = re.compile(r'^\s*version\s*=\s*"\d+\.\d+\.\d+\.\d+"\s*$', re.ASCII)
_PYPI_WHEEL_HOST = "https://files.pythonhosted.org/packages/"


@dataclass(frozen=True)
class SanitizationRule:
    """Named regex rule checked across repository text files."""

    rule_id: str
    description: str
    pattern: re.Pattern[str]
    hints: tuple[str, ...] = ()


@dataclass(frozen=True)
class SanitizationViolation:
    """Single sanitization violation found in a repository file."""

    path: str
    line_no: int
    rule_id: str
    match: str
    description: str


RULES: tuple[SanitizationRule, ...] = (
    SanitizationRule(
        rule_id="private-ip",
        description="RFC1918 private IPv4 address",
        pattern=re.compile(
            r"(?<![\d.])(?:192\.168\.\d{1,3}\.\d{1,3}"
            r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])",
            re.ASCII,
        ),
        hints=("192.168.", "10.", "172."),
    ),
    SanitizationRule(
        rule_id="personal-home-path",
        description="Personal absolute home directory path",
        pattern=re.compile(r"(?:/home|/Users)/[A-Za-z0-9_.-]+", re.ASCII),
        hints=("/home/", "/users/"),
    ),
    SanitizationRule(
        rule_id="internal-storage-path",
        description="Internal shared storage mount or mirror path",
        pattern=re.compile(
            r"/mnt/[A-Za-z0-9_.-]+|@models|modelscope/repos|huggingface/repos",  # sanitize: allow
            re.ASCII,
        ),
        hints=("/mnt/", "@models", "modelscope/repos", "huggingface/repos"),  # sanitize: allow
    ),
    SanitizationRule(
        rule_id="internal-hostname",
        description="Internal LAN or gateway hostname",
        pattern=re.compile(
            r"\b(?:lan-\d+-[A-Za-z0-9_-]*|egress-[A-Za-z0-9_-]+)\b",  # sanitize: allow
            re.IGNORECASE | re.ASCII,
        ),
        hints=("lan-", "egress-"),  # sanitize: allow
    ),
    SanitizationRule(
        rule_id="local-venv-path",
        description="Machine-local virtualenv path under .local/",
        pattern=re.compile(
            r"\.local/[A-Za-z0-9_.-]*venv[A-Za-z0-9_.-]*",  # sanitize: allow
            re.ASCII,
        ),
        hints=(".local/",),
    ),
    SanitizationRule(
        rule_id="secret-token",
        description="Potential API key, PAT, or private key material",
        pattern=re.compile(
            r"(?:sk-[A-Za-z0-9]{12,}"
            r"|ghp_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|AIza[0-9A-Za-z_-]{20,}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
            re.ASCII,
        ),
        hints=("sk-", "ghp_", "github_pat_", "aiza", "xox", "private key"),
    ),
)


def load_extra_rules(extra_path: Path) -> tuple[SanitizationRule, ...]:
    """Load optional untracked local regex patterns from `extra_path`."""
    if not extra_path.is_file():
        return ()
    extra: list[SanitizationRule] = []
    for idx, raw_line in enumerate(extra_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        extra.append(
            SanitizationRule(
                rule_id=f"local-extra-{idx}",
                description="Local extra sanitization rule",
                pattern=re.compile(line, re.IGNORECASE | re.ASCII),
            )
        )
    return tuple(extra)


def _is_line_allowed(line: str, rule_id: str) -> bool:
    if f"{ALLOW_MARKER}[{rule_id}]" in line:
        return True
    if rule_id == "secret-token":
        return False
    return ALLOW_MARKER in line


def scan_text(
    text: str,
    rel_path: str,
    *,
    rules: Sequence[SanitizationRule] = RULES,
) -> list[SanitizationViolation]:
    """Scan decoded file contents and return all sanitization violations."""
    lowered = text.lower()
    active_rules = [
        rule for rule in rules if not rule.hints or any(h in lowered for h in rule.hints)
    ]
    if not active_rules:
        return []

    violations: list[SanitizationViolation] = []
    for rule in active_rules:
        for match in rule.pattern.finditer(text):
            pos = match.start()
            line_start = text.rfind("\n", 0, pos) + 1
            line_end = text.find("\n", pos)
            line = text[line_start:] if line_end == -1 else text[line_start:line_end]
            if _is_line_allowed(line, rule.rule_id):
                continue
            if (
                rel_path == "uv.lock"
                and rule.rule_id == "private-ip"
                and (
                    _LOCKFILE_VERSION_LINE_RE.match(line) is not None
                    or (_PYPI_WHEEL_HOST in line and f"-{match.group(0)}-" in line)
                )
            ):
                continue
            line_no = text.count("\n", 0, line_start) + 1
            violations.append(
                SanitizationViolation(
                    path=rel_path,
                    line_no=line_no,
                    rule_id=rule.rule_id,
                    match=match.group(0),
                    description=rule.description,
                )
            )
    violations.sort(key=lambda v: (v.line_no, v.rule_id, v.match))
    return violations


def scan_file(
    file_path: Path,
    rel_path: str,
    *,
    rules: Sequence[SanitizationRule] = RULES,
) -> list[SanitizationViolation]:
    """Scan a single file on disk, skipping binary or missing files."""
    if not file_path.is_file():
        return []
    raw = file_path.read_bytes()
    if b"\x00" in raw:
        return []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return []
    return scan_text(text, rel_path, rules=rules)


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


def list_tracked_files(repo_root: Path) -> list[str]:
    """Return all tracked and untracked non-ignored paths under `repo_root`.

    Falls back to a deterministic directory walk when `repo_root` is a plain
    non-Git directory (for example, a staged Open-Core export tree prior to
    optional `--init-orphan-git`).
    """
    if not (repo_root / ".git").exists():
        entries: list[str] = []
        for path in sorted(repo_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if any(part in _WALK_SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            entries.append(rel.as_posix())
        return entries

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
    seen: set[str] = set()
    entries = []
    for entry in raw.split("\0"):
        if entry and entry not in seen:
            seen.add(entry)
            entries.append(entry)
    return entries


def scan_repo(
    repo_root: Path,
    *,
    rel_paths: Iterable[str] | None = None,
    rules: Sequence[SanitizationRule] = RULES,
    extra_rules_paths: Sequence[Path] = (),
) -> tuple[int, list[SanitizationViolation]]:
    """Scan tracked and untracked non-ignored files under `repo_root`."""
    paths = list(rel_paths) if rel_paths is not None else list_tracked_files(repo_root)
    loaded_extra: list[SanitizationRule] = list(load_extra_rules(repo_root / EXTRA_RULES_RELPATH))
    seen_extra = {(repo_root / EXTRA_RULES_RELPATH).resolve()}
    for extra_path in extra_rules_paths:
        resolved = Path(extra_path).expanduser().resolve()
        if resolved not in seen_extra:
            seen_extra.add(resolved)
            loaded_extra.extend(load_extra_rules(resolved))
    effective_rules = (*rules, *loaded_extra)
    violations: list[SanitizationViolation] = []
    for rel_path in paths:
        violations.extend(scan_file(repo_root / rel_path, rel_path, rules=effective_rules))
    return len(paths), violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check repository files for internal/private paths, hosts, IPs, and secrets."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (default: repo containing this script).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional subset of repo-relative files to scan instead of all repo files.",
    )
    parser.add_argument(
        "--extra-rules",
        action="append",
        type=Path,
        default=[],
        help=(
            "Optional additional regex rule file(s) to overlay "
            "(e.g., .local/sanitization-extra.txt)."
        ),
    )
    args = parser.parse_args(argv)

    repo_root = args.repo.resolve()
    file_count, violations = scan_repo(
        repo_root,
        rel_paths=args.files,
        extra_rules_paths=args.extra_rules,
    )
    if violations:
        print(
            f"[sanitization] FAILED: {len(violations)} violation(s) across {file_count} files:",
            file=sys.stderr,
        )
        for v in violations:
            print(
                f"  {v.path}:{v.line_no} [{v.rule_id}] {v.match!r} ({v.description})",
                file=sys.stderr,
            )
        return 1

    print(f"[sanitization] OK ({file_count} repository files clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
