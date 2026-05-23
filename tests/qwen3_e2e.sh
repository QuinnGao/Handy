#!/usr/bin/env bash
# End-to-end smoke test for the Handy + Qwen3-ASR build.
#
# Sanity-checks the full chain without a UI:
#   1. uv is available
#   2. The bundled sidecar deps install (uv sync)
#   3. The sidecar starts on a free port and responds to /health
#   4. POSTing a short WAV returns a JSON transcript
#
# Run from the repo root:
#   bash Handy/tests/qwen3_e2e.sh
#
# Skips on CI by default unless QWEN3_E2E=1 is set.
set -euo pipefail

if [[ "${CI:-}" == "true" && "${QWEN3_E2E:-0}" != "1" ]]; then
  echo "[e2e] CI detected and QWEN3_E2E!=1 — skipping (heavyweight test)."
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIDECAR_DIR="$REPO_ROOT/src-tauri/resources/qwen3-asr-sidecar"
PORT="${PORT:-18802}"
MODEL="${QWEN3_ASR_MODEL:-Qwen/Qwen3-ASR-0.6B}"

cd "$SIDECAR_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "[e2e] uv not installed. Install with: brew install uv" >&2
  exit 1
fi

echo "[e2e] uv sync (idempotent)…"
uv sync --frozen

echo "[e2e] launching sidecar on :$PORT (model=$MODEL)…"
QWEN3_ASR_MODEL="$MODEL" QWEN3_PRELOAD=1 \
  uv run --frozen uvicorn server:app \
    --host 127.0.0.1 --port "$PORT" --log-level warning --no-access-log \
    > "$REPO_ROOT/qwen3-e2e.log" 2>&1 &
SIDECAR_PID=$!

cleanup() {
  if kill -0 "$SIDECAR_PID" 2>/dev/null; then
    kill "$SIDECAR_PID" 2>/dev/null || true
    wait "$SIDECAR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[e2e] polling /health (timeout 300s)…"
deadline=$((SECONDS + 300))
while (( SECONDS < deadline )); do
  if curl -s "http://127.0.0.1:$PORT/health" \
       | grep -q '"loaded":[[:space:]]*true'; then
    echo "[e2e] sidecar healthy"
    break
  fi
  sleep 2
done

if ! curl -s "http://127.0.0.1:$PORT/health" | grep -q '"loaded":[[:space:]]*true'; then
  echo "[e2e] sidecar did not become healthy in time" >&2
  tail -50 "$REPO_ROOT/qwen3-e2e.log" >&2 || true
  exit 1
fi

SILENCE_WAV="$(mktemp -t qwen3-e2e-XXXX).wav"
python3 - <<EOF
import wave, struct
with wave.open("$SILENCE_WAV", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    wf.writeframes(struct.pack("<" + "h" * 16000, *([0] * 16000)))
EOF

echo "[e2e] POST /v1/audio/transcriptions…"
RESP="$(curl -sf "http://127.0.0.1:$PORT/v1/audio/transcriptions" \
  -F "file=@$SILENCE_WAV;type=audio/wav" \
  -F "language=zh")"

echo "[e2e] response: $RESP"
rm -f "$SILENCE_WAV"
if ! echo "$RESP" | grep -q '"text"'; then
  echo "[e2e] response missing text field" >&2
  exit 1
fi

echo "[e2e] PASS"
