#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1. Repo-governance context audit & ADR index check (skip gracefully if aia-skills is absent)
GOVERNANCE_DIR="${AIA_SKILLS_GOVERNANCE_DIR:-$HOME/.local/share/aia-skills/skills/repo-governance/scripts}"
if [ -f "$GOVERNANCE_DIR/audit-context.py" ]; then
  python3 "$GOVERNANCE_DIR/audit-context.py" --repo "$REPO_ROOT" --fail-on links,names,adr-index,provisional
else
  echo "[check] repo-governance audit-context.py not found; skipping context audit"
fi

if [ -f "$GOVERNANCE_DIR/adr-index.py" ]; then
  python3 "$GOVERNANCE_DIR/adr-index.py" --repo "$REPO_ROOT"
else
  echo "[check] repo-governance adr-index.py not found; skipping ADR index check"
fi

# 2. Open-source sanitization guard (zero-dependency pure Python, < 0.05s)
python3 "$REPO_ROOT/scripts/check_sanitization.py" --repo "$REPO_ROOT"

# 3. Ruff lint & format check
RUFF_TARGETS=(packages tests eval bench scripts/check_sanitization.py scripts/build_fatbin_cache.py scripts/export_public_repo.py docker/apply_vllm_bitloom_overlay.py)
if command -v ruff >/dev/null 2>&1; then
  ruff check "${RUFF_TARGETS[@]}"
  ruff format --check "${RUFF_TARGETS[@]}"
elif [ -x "$REPO_ROOT/.venv/bin/ruff" ]; then
  "$REPO_ROOT/.venv/bin/ruff" check "${RUFF_TARGETS[@]}"
  "$REPO_ROOT/.venv/bin/ruff" format --check "${RUFF_TARGETS[@]}"
else
  echo "[check] ruff not found; install dev dependencies with 'uv sync'" >&2
  exit 1
fi
