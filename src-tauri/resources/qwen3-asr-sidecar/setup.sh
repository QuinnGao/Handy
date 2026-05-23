#!/usr/bin/env bash
# One-shot setup using uv: provision Python 3.12 + sync deps into .venv.
# Idempotent — re-running is safe and fast (cached).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  cat >&2 <<EOF
[setup] uv not found in PATH.
Install via:
  macOS:  brew install uv
  any:    curl -LsSf https://astral.sh/uv/install.sh | sh
EOF
  exit 1
fi

echo "[setup] uv: $(uv --version)"
echo "[setup] syncing dependencies (uv handles Python install + venv + lockfile)"

# uv sync will:
#  1. install Python 3.12 if not present (via uv's managed toolchain)
#  2. create .venv if missing
#  3. resolve deps and write uv.lock
#  4. install everything into .venv
uv sync

echo ""
echo "[setup] done. Start the server with:"
echo "    bash start.sh"
echo ""
echo "First request will download model weights (~7 GB) to ~/.cache/huggingface"
