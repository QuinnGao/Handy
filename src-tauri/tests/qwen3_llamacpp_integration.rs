//! End-to-end test that spawns the real `llama-mtmd-cli` against the
//! 0.6B Qwen3-ASR model. First run pulls ~800 MB from HuggingFace.
//!
//! Gated behind the `qwen3-integration` feature so CI doesn't pay the
//! download/inference cost. Run locally:
//!
//! ```bash
//! cd Handy/src-tauri
//! cargo test --features qwen3-integration --test qwen3_llamacpp_integration -- --nocapture
//! ```

#![cfg(feature = "qwen3-integration")]

use handy_app_lib::audio_toolkit::Qwen3LlamaCppRunner;

#[test]
fn transcribe_silence_round_trip() {
    if which::which("llama-mtmd-cli").is_err() {
        eprintln!("llama-mtmd-cli missing on PATH; skipping (brew install llama.cpp)");
        return;
    }

    let runner =
        Qwen3LlamaCppRunner::new("ggml-org/Qwen3-ASR-0.6B-GGUF:Q8_0".to_string()).unwrap();

    // 0.5 s of silence at 16 kHz mono.
    let samples: Vec<f32> = vec![0.0; 8_000];
    let text = runner
        .transcribe(&samples, 16_000, Some("zh"))
        .expect("transcribe should succeed");

    eprintln!("got transcript: {:?}", text);
    // Silence usually yields very little; we just assert the call returned.
}
