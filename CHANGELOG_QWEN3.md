# handy-qwen changelog

Fork-specific changes layered on top of upstream `cjpais/Handy` master.

## 0.1.0-qwen3 — 2026-05-24

### Added

- **Qwen3-ASR transcription backend** via a local Python FastAPI sidecar
  (`src-tauri/resources/qwen3-asr-sidecar/`). Supports both 1.7B and 0.6B
  variants — selectable from the standard model picker.
- New Rust manager `Qwen3SidecarManager` (`src-tauri/src/managers/qwen3_sidecar.rs`)
  that owns the sidecar subprocess lifecycle (install via `uv sync`,
  start, health-poll, stop, orphan cleanup).
- New Rust HTTP client `Qwen3SidecarClient`
  (`src-tauri/src/audio_toolkit/qwen3_client.rs`) speaking the
  OpenAI-Whisper transcription protocol.
- Tauri commands:
  - `get_qwen3_sidecar_state`
  - `install_qwen3_sidecar`
  - `stop_qwen3_sidecar`
- Settings UI: new `Qwen3SidecarStatus` card on the Models page showing
  install/run state with Install / Stop buttons.

### Changed

- App `identifier` switched from `com.pais.handy` to `com.handy-qwen` so
  this fork's settings, models, and sidecar venv do not collide with a
  stock Handy install on the same machine.
- `EngineType` and `LoadedEngine` enums gained a `Qwen3Sidecar` variant.
- `ModelManager::download_model` short-circuits for Qwen3 models with a
  pointer to `install_qwen3_sidecar`.

### Tests

- 10 new Rust unit tests covering the HTTP client (with `mockito`), state
  machine, port allocator, venv-presence detection, language map.
- 7 Python `pytest` tests for `server.py` against a mocked transcriber.
- 1 Rust integration test (feature-gated `qwen3-integration`) that boots
  the real sidecar with the 0.6B model.
- `tests/qwen3_e2e.sh` end-to-end shell smoke test.

### Out of scope (first release)

- Windows / Linux platform support (macOS Apple Silicon only)
- Streaming partial-result transcription
- Code-signed installers
- Custom acoustic prompt support (Qwen3 has a `prompt` field — UI hook TODO)
