//! Synchronous HTTP client for the Qwen3-ASR sidecar.
//!
//! Talks to a local FastAPI process implementing the OpenAI Whisper
//! transcription API. The sidecar source lives in
//! `src-tauri/resources/qwen3-asr-sidecar/`; see `server.py` for the contract.
//!
//! Uses `ureq` (pure-sync, no tokio) on purpose. `TranscriptionManager::
//! transcribe` is sync and runs from inside Tauri's async runtime via
//! `actions.rs`; `reqwest::blocking` would create + drop an internal tokio
//! runtime per call and panic with "Cannot drop a runtime in a context where
//! blocking is not allowed."

use std::io::Cursor;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use serde::Deserialize;

const TARGET_SAMPLE_RATE: u32 = 16_000;
const READ_TIMEOUT_SECS: u64 = 600; // first transcribe pulls weights
const CONNECT_TIMEOUT_SECS: u64 = 5;

/// Mirrors the JSON returned by `GET /health` on the sidecar.
#[derive(Debug, Deserialize, Clone)]
pub struct Qwen3HealthStatus {
    pub ok: bool,
    pub service: String,
    pub device: String,
    pub dtype: String,
    pub loaded: bool,
    pub model: String,
}

#[derive(Debug, Deserialize)]
struct TranscriptionResponse {
    text: String,
    #[serde(default)]
    #[allow(dead_code)]
    language: Option<String>,
}

/// Synchronous client for a single sidecar instance bound to one port.
pub struct Qwen3SidecarClient {
    base_url: String,
    agent: ureq::Agent,
}

impl Qwen3SidecarClient {
    pub fn new(port: u16) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .timeout_read(Duration::from_secs(READ_TIMEOUT_SECS))
            .build();
        Self {
            base_url: format!("http://127.0.0.1:{}", port),
            agent,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn health(&self) -> Result<Qwen3HealthStatus> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .agent
            .get(&url)
            .call()
            .with_context(|| format!("GET {} failed", url))?;
        if resp.status() != 200 {
            return Err(anyhow!("sidecar health returned {}", resp.status()));
        }
        let body: Qwen3HealthStatus =
            resp.into_json().context("parse /health response")?;
        Ok(body)
    }

    /// Send audio to `/v1/audio/transcriptions` and return the transcript.
    ///
    /// `samples` are mono `f32` in `[-1.0, 1.0]`. We re-encode them as a
    /// 16-bit PCM WAV at `sample_rate` and post as `multipart/form-data`.
    pub fn transcribe(
        &self,
        samples: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let wav_bytes = encode_wav_f32_mono(samples, sample_rate)
            .context("encoding samples as WAV for sidecar upload")?;

        let url = format!("{}/v1/audio/transcriptions", self.base_url);
        let (body, content_type) = build_multipart(
            wav_bytes,
            language.map(normalize_language),
        );

        let resp = self
            .agent
            .post(&url)
            .set("content-type", &content_type)
            .send_bytes(&body);

        match resp {
            Ok(r) => {
                let parsed: TranscriptionResponse = r
                    .into_json()
                    .context("parse /v1/audio/transcriptions response")?;
                Ok(parsed.text)
            }
            Err(ureq::Error::Status(code, r)) => {
                let body = r.into_string().unwrap_or_default();
                Err(anyhow!(
                    "sidecar returned {} for transcribe: {}",
                    code,
                    truncate(&body, 500)
                ))
            }
            Err(ureq::Error::Transport(t)) => {
                Err(anyhow!("transport error calling {}: {}", url, t))
            }
        }
    }
}

/// Encode a mono `f32` buffer as a 16-bit PCM WAV blob in memory.
fn encode_wav_f32_mono(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut buf = Cursor::new(Vec::<u8>::with_capacity(samples.len() * 2 + 44));
    {
        let mut writer = WavWriter::new(&mut buf, spec).context("WavWriter::new")?;
        for s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let v = (clamped * i16::MAX as f32) as i16;
            writer.write_sample(v).context("write_sample")?;
        }
        writer.finalize().context("WavWriter::finalize")?;
    }
    Ok(buf.into_inner())
}

/// Hand-roll a minimal `multipart/form-data` body. ureq's `serde_multipart`
/// helper requires building intermediate `File` objects; this is simpler.
fn build_multipart(wav: Vec<u8>, language: Option<&str>) -> (Vec<u8>, String) {
    // 32-char hex boundary — long enough to be unique vs WAV bytes.
    let boundary = format!("----handyqwen3{:x}", rand_u128());
    let content_type = format!("multipart/form-data; boundary={}", boundary);

    let mut body: Vec<u8> = Vec::with_capacity(wav.len() + 512);
    let push = |b: &mut Vec<u8>, s: &str| b.extend_from_slice(s.as_bytes());

    // model
    push(&mut body, &format!("--{}\r\n", boundary));
    push(
        &mut body,
        "content-disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr\r\n",
    );

    // response_format
    push(&mut body, &format!("--{}\r\n", boundary));
    push(
        &mut body,
        "content-disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n",
    );

    // language (optional)
    if let Some(lang) = language {
        push(&mut body, &format!("--{}\r\n", boundary));
        push(
            &mut body,
            &format!(
                "content-disposition: form-data; name=\"language\"\r\n\r\n{}\r\n",
                lang
            ),
        );
    }

    // file
    push(&mut body, &format!("--{}\r\n", boundary));
    push(
        &mut body,
        "content-disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n",
    );
    push(&mut body, "content-type: audio/wav\r\n\r\n");
    body.extend_from_slice(&wav);
    push(&mut body, "\r\n");

    push(&mut body, &format!("--{}--\r\n", boundary));
    (body, content_type)
}

/// Cheap pseudo-random boundary. Not security-sensitive — just needs to
/// avoid clashing with WAV bytes within a single request.
fn rand_u128() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Map an ISO-639-1 code (or Qwen3 full name pass-through) to the
/// `language=` value the sidecar expects.
///
/// Mirrors `server.py::_LANG_MAP` to keep both ends in sync.
pub fn normalize_language(value: &str) -> &str {
    match value.to_lowercase().as_str() {
        "zh" | "zh-hans" | "zh-hant" => "Chinese",
        "en" => "English",
        "ja" => "Japanese",
        "ko" => "Korean",
        "yue" => "Cantonese",
        "fr" => "French",
        "de" => "German",
        "es" => "Spanish",
        "pt" => "Portuguese",
        "it" => "Italian",
        "ru" => "Russian",
        "ar" => "Arabic",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "id" => "Indonesian",
        "tr" => "Turkish",
        "hi" => "Hindi",
        "ms" => "Malay",
        "nl" => "Dutch",
        "sv" => "Swedish",
        "da" => "Danish",
        "fi" => "Finnish",
        "pl" => "Polish",
        "cs" => "Czech",
        _ => value,
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}…", &s[..max])
    }
}

pub const TARGET_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_wav_round_trip() {
        let samples: Vec<f32> = (0..1600)
            .map(|i| (i as f32 / 100.0).sin() * 0.5)
            .collect();
        let bytes = encode_wav_f32_mono(&samples, 16_000).expect("encode");
        assert!(bytes.len() > 44, "wav must contain header + data");
        let reader =
            hound::WavReader::new(Cursor::new(&bytes)).expect("reread wav");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(reader.duration() as usize, samples.len());
    }

    #[test]
    fn language_map_handles_iso_and_passthrough() {
        assert_eq!(normalize_language("zh"), "Chinese");
        assert_eq!(normalize_language("ZH"), "Chinese");
        assert_eq!(normalize_language("zh-Hans"), "Chinese");
        assert_eq!(normalize_language("yue"), "Cantonese");
        // Unknown values pass through verbatim — e.g. Qwen3 full names.
        assert_eq!(normalize_language("Sichuan"), "Sichuan");
    }

    #[test]
    fn multipart_body_contains_required_parts() {
        let wav = vec![0u8, 1, 2, 3, 4];
        let (body, ctype) = build_multipart(wav.clone(), Some("Chinese"));
        assert!(ctype.starts_with("multipart/form-data; boundary="));
        let body_str = String::from_utf8_lossy(&body).to_string();
        assert!(body_str.contains("name=\"model\""));
        assert!(body_str.contains("qwen3-asr"));
        assert!(body_str.contains("name=\"response_format\""));
        assert!(body_str.contains("name=\"language\""));
        assert!(body_str.contains("Chinese"));
        assert!(body_str.contains("filename=\"audio.wav\""));
        // raw wav bytes must be present after the audio/wav header
        assert!(body.windows(wav.len()).any(|w| w == wav.as_slice()));
    }

    /// `mockito` ships its own tiny HTTP server; we point a fresh
    /// `Qwen3SidecarClient` at it and verify request/response shape.
    #[test]
    fn transcribe_with_mock_server() {
        use mockito::Server;

        let mut server = Server::new();
        let url = server.url();
        let port: u16 = url
            .strip_prefix("http://127.0.0.1:")
            .or_else(|| url.strip_prefix("http://localhost:"))
            .and_then(|p| p.parse().ok())
            .expect("mock URL parse");

        let mock = server
            .mock("POST", "/v1/audio/transcriptions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"text":"你好世界","language":"Chinese"}"#)
            .create();

        let client = Qwen3SidecarClient::new(port);
        let samples = vec![0.1f32, -0.1, 0.2, -0.2];
        let text = client
            .transcribe(&samples, 16_000, Some("zh"))
            .expect("transcribe ok");
        assert_eq!(text, "你好世界");
        mock.assert();
    }

    #[test]
    fn health_returns_parsed_status() {
        use mockito::Server;

        let mut server = Server::new();
        let url = server.url();
        let port: u16 = url
            .strip_prefix("http://127.0.0.1:")
            .or_else(|| url.strip_prefix("http://localhost:"))
            .and_then(|p| p.parse().ok())
            .expect("mock URL parse");

        server
            .mock("GET", "/health")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                r#"{"ok":true,"service":"qwen3-asr","device":"mps","dtype":"torch.float16","loaded":true,"model":"Qwen/Qwen3-ASR-1.7B"}"#,
            )
            .create();

        let client = Qwen3SidecarClient::new(port);
        let h = client.health().expect("health ok");
        assert!(h.ok);
        assert_eq!(h.service, "qwen3-asr");
        assert!(h.loaded);
    }

    #[test]
    fn transcribe_propagates_http_error() {
        use mockito::Server;

        let mut server = Server::new();
        let url = server.url();
        let port: u16 = url
            .strip_prefix("http://127.0.0.1:")
            .or_else(|| url.strip_prefix("http://localhost:"))
            .and_then(|p| p.parse().ok())
            .expect("mock URL parse");

        server
            .mock("POST", "/v1/audio/transcriptions")
            .with_status(500)
            .with_body("model not loaded")
            .create();

        let client = Qwen3SidecarClient::new(port);
        let err = client
            .transcribe(&[0.0, 0.1, 0.2], 16_000, None)
            .expect_err("expected error");
        let msg = format!("{}", err);
        assert!(msg.contains("500"), "got: {}", msg);
    }
}
