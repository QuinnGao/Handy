#!/usr/bin/env bash
# Launch the qwen3 sidecar via uv (auto-syncs deps + activates venv).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-8801}"
HOST="${HOST:-127.0.0.1}"
WORKERS="${WORKERS:-1}"

echo "[start] qwen3-asr-sidecar -> http://$HOST:$PORT  (workers=$WORKERS)"
echo "[start] tip: QWEN3_PRELOAD=1 to load models at boot instead of lazily."
echo ""

# `uv run` ensures .venv is up to date with pyproject.toml + uv.lock before exec.
exec uv run --frozen uvicorn server:app \
  --host "$HOST" \
  --port "$PORT" \
  --workers "$WORKERS" \
  --log-level info \
  --no-access-log
