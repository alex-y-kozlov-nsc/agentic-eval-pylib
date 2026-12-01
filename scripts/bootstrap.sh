#!/usr/bin/env bash
set -euo pipefail

command -v mise >/dev/null || { echo "mise is required"; exit 1; }
command -v uv >/dev/null || { echo "uv is required"; exit 1; }

mise install
uv venv .venv

# Dev-time sync: creates uv.lock on the first run of a fresh template, or updates a stale one.
had_lock=0
[ -f uv.lock ] && had_lock=1
uv sync --dev

echo "Bootstrap done. Activate with: source .venv/bin/activate"
if [ "$had_lock" -eq 0 ]; then
  echo "uv.lock was created. Commit it together with pyproject.toml."
  echo "CI, Docker builds and 'make reset' use --locked and require it."
fi
