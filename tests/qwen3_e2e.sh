#!/usr/bin/env bash
# End-to-end smoke test for Qwen3-ASR via llama-mtmd-cli.
#
# Sanity-checks the call shape Handy uses without booting the full Tauri app:
#   1. `llama-mtmd-cli` is on PATH (brew install llama.cpp)
#   2. We can spawn it with -hf + --audio + -p on a fresh WAV
#   3. stdout contains the `<asr_text>` marker we parse against
#
# First run downloads ~800 MB (0.6B Q8_0) into ~/.cache/huggingface.
#
#   bash Handy/tests/qwen3_e2e.sh
#
# Skips on CI unless QWEN3_E2E=1.
set -euo pipefail

if [[ "${CI:-}" == "true" && "${QWEN3_E2E:-0}" != "1" ]]; then
  echo "[e2e] CI detected and QWEN3_E2E!=1 — skipping (heavyweight test)."
  exit 0
fi

REPO_SPEC="${QWEN3_REPO_SPEC:-ggml-org/Qwen3-ASR-0.6B-GGUF:Q8_0}"

if ! command -v llama-mtmd-cli >/dev/null 2>&1; then
  echo "[e2e] llama-mtmd-cli not found on PATH." >&2
  echo "      Install with: brew install llama.cpp" >&2
  exit 1
fi

WAV="$(mktemp -t qwen3-e2e-XXXX).wav"
trap 'rm -f "$WAV"' EXIT

python3 - <<EOF
import wave, struct
with wave.open("$WAV", "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
    wf.writeframes(struct.pack("<" + "h" * 8000, *([0] * 8000)))
EOF

echo "[e2e] invoking llama-mtmd-cli (model=$REPO_SPEC)…"
# stderr suppressed (load/timing noise); stdout holds the transcript line.
OUT="$(llama-mtmd-cli \
  -hf "$REPO_SPEC" \
  --audio "$WAV" \
  -p "Transcribe the audio." 2>/dev/null || true)"

echo "[e2e] stdout:"
echo "$OUT"

if ! echo "$OUT" | grep -q '<asr_text>'; then
  echo "[e2e] FAIL: expected <asr_text> marker in stdout" >&2
  exit 1
fi

echo "[e2e] PASS"
