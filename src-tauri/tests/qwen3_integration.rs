//! End-to-end integration tests for the Qwen3 sidecar.
//!
//! These tests **spawn a real Python sidecar** (via `uv run uvicorn ...`) so
//! they require:
//!   1. `uv` on PATH
//!   2. `~/.cache/huggingface` populated with the model weights, OR a fast
//!      network connection so first-run download finishes within the timeout
//!
//! They are feature-gated behind `qwen3-integration` because they:
//!   * download multi-GB weights on first run
//!   * use real macOS MPS / CUDA / CPU compute
//!   * take 60+ seconds end-to-end
//!
//! Run locally with:
//!
//! ```bash
//! cd Handy/src-tauri
//! cargo test --features qwen3-integration --test qwen3_integration -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "qwen3-integration")]

use std::process::Command;
use std::time::{Duration, Instant};

use handy_app_lib::audio_toolkit::Qwen3SidecarClient;

const SIDECAR_DIR: &str = "resources/qwen3-asr-sidecar";
const PORT: u16 = 18801; // outside the normal 8801..8810 range to avoid clashing

#[test]
fn end_to_end_transcribe_real_sidecar() {
    // Skip if uv missing — failures here should be infrastructure, not bug.
    if which::which("uv").is_err() {
        eprintln!("uv missing, skipping qwen3 integration test");
        return;
    }

    // Spawn `uvicorn server:app --port <PORT>` with the 0.6B model (smaller
    // first-time download).
    let mut child = Command::new("uv")
        .arg("run")
        .arg("--frozen")
        .arg("uvicorn")
        .arg("server:app")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(PORT.to_string())
        .current_dir(SIDECAR_DIR)
        .env("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")
        .env("QWEN3_PRELOAD", "1")
        .spawn()
        .expect("spawn uvicorn");

    // Wait for /health to report ok (up to 5 min for first-run download).
    let client = Qwen3SidecarClient::new(PORT);
    let deadline = Instant::now() + Duration::from_secs(300);
    let mut healthy = false;
    while Instant::now() < deadline {
        if let Ok(h) = client.health() {
            if h.ok && h.loaded {
                healthy = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    }

    if !healthy {
        let _ = child.kill();
        panic!("sidecar never became healthy");
    }

    // 1 second of silence at 16 kHz mono.
    let silence: Vec<f32> = vec![0.0; 16_000];
    let result = client.transcribe(&silence, 16_000, Some("zh"));
    let _ = child.kill();

    let text = result.expect("transcribe ok");
    // Silence -> empty (or near-empty) text. We just assert the call returned.
    eprintln!("transcript: {:?}", text);
}
