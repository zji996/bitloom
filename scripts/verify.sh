#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SPEED="${AIA_SKILLS_ITERATION_SPEED:-$HOME/.local/share/aia-skills/skills/iteration-speed/scripts/iteration-speed}"

run_step() {
  local name=$1
  shift
  if [ -x "$SPEED" ]; then
    "$SPEED" step --name "bitloom $name" --key "python3 --version" -- "$@"
  else
    "$@"
  fi
}

run_pytest() {
  if [ -x "$REPO_ROOT/.venv/bin/pytest" ]; then
    "$REPO_ROOT/.venv/bin/pytest"
  elif command -v uv >/dev/null 2>&1; then
    uv sync --offline --frozen --quiet 2>/dev/null || uv sync --quiet
    "$REPO_ROOT/.venv/bin/pytest"
  else
    pytest
  fi
}

run_gate() {
  run_step check bash scripts/check.sh
  run_step tests run_pytest
}

if [ -x "$SPEED" ]; then
  "$SPEED" gate --name full -- bash -c '
    set -euo pipefail
    REPO_ROOT="'"$REPO_ROOT"'"
    SPEED="'"$SPEED"'"
    "$SPEED" step --name "bitloom check" --key "python3 --version" -- bash "$REPO_ROOT/scripts/check.sh"
    if [ ! -x "$REPO_ROOT/.venv/bin/pytest" ] && command -v uv >/dev/null 2>&1; then
      (cd "$REPO_ROOT" && (uv sync --offline --frozen --quiet 2>/dev/null || uv sync --quiet))
    fi
    "$SPEED" step --name "bitloom tests" --key "python3 --version" -- "$REPO_ROOT/.venv/bin/pytest"
  '
else
  run_gate
fi
