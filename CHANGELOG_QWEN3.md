# handy-qwen changelog

Fork-specific changes layered on top of upstream `cjpais/Handy` master.

## 0.2.0-qwen3 — 2026-05-24

**Breaking redesign:** replaced the Python FastAPI sidecar with a thin
spawn-CLI wrapper around llama.cpp's `llama-mtmd-cli` + Qwen3-ASR GGUF.

### Why

The sidecar (uv + PyTorch + transformers + FastAPI) hit three issues
fast: `reqwest::blocking` panicking inside Tauri's tokio runtime,
PRELOAD blocking `/health` while the 3.5 GB weights downloaded, and an
"Install" UX disjoint from how every other Handy engine (Whisper /
Parakeet / Moonshine / SenseVoice / GigaAM / Canary / Cohere) is loaded.

llama.cpp ships the Qwen3-ASR GGUF (Q8_0 ≈ 0.8 GB / 1.5 GB) with Metal
acceleration and downloads weights itself via `-hf <repo>:<quant>`.
Spawn cost is ~200 ms; transcription is 3–5× faster than PyTorch MPS on
the same hardware. No Python runtime, no venv, no HTTP, no port
conflicts.

### Added

- `Qwen3LlamaCppRunner` (`src-tauri/src/audio_toolkit/qwen3_llamacpp.rs`)
  — wraps `llama-mtmd-cli`. Per call: writes audio to a temp WAV,
  spawns the CLI with `-hf <repo>:<quant> --audio <wav> -p <prompt>`,
  parses the `<asr_text>…` payload from stdout, deletes the WAV.
- `EngineType::Qwen3LlamaCpp` + `LoadedEngine::Qwen3LlamaCpp(...)`.
- HF cache check (`qwen3_llamacpp_cached`) for `is_downloaded` so the
  model picker shows the right state without spawning anything.
- Integration test `tests/qwen3_llamacpp_integration.rs` (feature
  `qwen3-integration`) that boots the real CLI against the 0.6B model.
- Rewritten `tests/qwen3_e2e.sh` — pure shell, no Python venv.

### Removed

- `managers/qwen3_sidecar.rs` (~600 LOC)
- `audio_toolkit/qwen3_client.rs`
- `commands/qwen3_sidecar.rs`
- `resources/qwen3-asr-sidecar/` (server.py, pyproject.toml, uv.lock,
  pytest suite — all of it)
- `components/settings/Qwen3SidecarStatus.tsx` and its i18n strings
- `tauri-plugin-shell` / `ureq` / `libc` dependencies that were only
  there for the sidecar
- Tauri `RunEvent::ExitRequested` shutdown hook (no long-lived process
  to stop now)

### User-facing

- Requires `brew install llama.cpp` (provides `llama-mtmd-cli` on PATH).
  Handy errors with a friendly message if missing.
- First transcription downloads ~0.8 GB (0.6B Q8_0) or ~1.5 GB (1.7B
  Q8_0) into `~/.cache/huggingface/hub` — no separate "install" step.
- Subsequent transcriptions: ~200 ms spawn + model inference.

## 0.1.0-qwen3 — 2026-05-24 (superseded)

Initial sidecar-based integration. Replaced by 0.2.0-qwen3 above.
