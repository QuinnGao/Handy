//! HTTP client for the Qwen3-ASR sidecar.
//!
//! Talks to a local FastAPI process implementing the OpenAI Whisper
//! transcription API. The sidecar source lives in
//! `src-tauri/resources/qwen3-asr-sidecar/`; see `server.py` for the contract.
//!
//! The client is **synchronous** by design — `TranscriptionManager::transcribe`
//! is sync, and we want to keep its signature uniform across engines.

use std::io::Cursor;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::blocking::{multipart, Client};
use serde::Deserialize;

const TARGET_SAMPLE_RATE: u32 = 16_000;
const CONNECT_TIMEOUT_SECS: u64 = 5;
const REQUEST_TIMEOUT_SECS: u64 = 600; // model load + first transcribe can be slow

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
    http: Client,
}

impl Qwen3SidecarClient {
    pub fn new(port: u16) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .build()
            .expect("reqwest blocking client build cannot fail with these settings");
        Self {
            base_url: format!("http://127.0.0.1:{}", port),
            http,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn health(&self) -> Result<Qwen3HealthStatus> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .send()
            .with_context(|| format!("GET {} failed", url))?;
        if !resp.status().is_success() {
            return Err(anyhow!("sidecar health returned {}", resp.status()));
        }
        let body: Qwen3HealthStatus = resp.json().context("parse /health response")?;
        Ok(body)
    }

    /// Send audio to `/v1/audio/transcriptions` and return the transcript.
    ///
    /// `samples` are expected to be mono `f32` in `[-1.0, 1.0]` at any
    /// sample rate; the audio is re-encoded to a 16-bit PCM WAV at the rate
    /// you pass in `sample_rate`. The sidecar internally handles resampling.
    /// To avoid an extra resample round-trip, callers should already feed
    /// 16 kHz audio when possible (matches the rest of the Handy pipeline).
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

        let mut form = multipart::Form::new()
            .text("model", "qwen3-asr")
            .text("response_format", "json")
            .part(
                "file",
                multipart::Part::bytes(wav_bytes)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .context("setting WAV mime")?,
            );

        if let Some(lang) = language {
            form = form.text("language", normalize_language(lang).to_string());
        }

        let url = format!("{}/v1/audio/transcriptions", self.base_url);
        let resp = self
            .http
            .post(&url)
            .multipart(form)
            .send()
            .with_context(|| format!("POST {} failed", url))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().unwrap_or_default();
            return Err(anyhow!(
                "sidecar returned {} for transcribe: {}",
                status,
                truncate(&body, 500)
            ));
        }

        let parsed: TranscriptionResponse =
            resp.json().context("parse /v1/audio/transcriptions response")?;
        Ok(parsed.text)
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
        // Reading back should match length and sample rate.
        let mut reader =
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
