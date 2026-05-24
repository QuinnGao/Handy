//! Spawn-CLI wrapper around llama.cpp's `llama-mtmd-cli` for Qwen3-ASR.
//!
//! Replaces the previous Python FastAPI sidecar with a single native binary.
//! Per transcription we:
//!   1. dump the f32 audio buffer to a temp WAV file (16-bit PCM, 16 kHz)
//!   2. spawn `llama-mtmd-cli -hf <repo>:<quant> --audio <wav> -p "<prompt>"`
//!   3. capture stdout, parse out the `<asr_text>…` payload
//!   4. delete the temp WAV
//!
//! llama.cpp downloads (and caches under `~/.cache/huggingface/hub`) both the
//! main weights and the mmproj audio encoder on first call, so there is no
//! Python/uv/HTTP machinery to manage.

use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use log::{debug, info};
use tempfile::NamedTempFile;

/// Default transcription prompt sent to the model. Qwen3-ASR's chat template
/// expects a transcription instruction in the user turn.
const DEFAULT_PROMPT: &str = "Transcribe the audio.";

/// Marker that wraps the model's transcription output on stdout, e.g.:
///   `language Chinese<asr_text>你好世界`
const ASR_OPEN: &str = "<asr_text>";
const ASR_CLOSE: &str = "</asr_text>";

/// Maximum time we'll wait for the CLI to produce output. The first call for
/// a fresh model has to download ~1 GB of weights from HuggingFace, so allow
/// a generous ceiling.
const TIMEOUT_SECS: u64 = 1200;

pub struct Qwen3LlamaCppRunner {
    /// Path to the `llama-mtmd-cli` binary on this machine.
    binary: PathBuf,
    /// HuggingFace repo + quant in the form `org/name:QUANT` (e.g.
    /// `ggml-org/Qwen3-ASR-0.6B-GGUF:Q8_0`).
    hf_repo_spec: String,
}

impl Qwen3LlamaCppRunner {
    pub fn new(hf_repo_spec: String) -> Result<Self> {
        let binary = find_llama_mtmd_cli()?;
        debug!(
            "qwen3 llamacpp runner: binary={} repo={}",
            binary.display(),
            hf_repo_spec
        );
        Ok(Self {
            binary,
            hf_repo_spec,
        })
    }

    pub fn hf_repo_spec(&self) -> &str {
        &self.hf_repo_spec
    }

    /// Run a single transcription. `samples` are mono f32 in [-1, 1] at
    /// `sample_rate` Hz; we re-encode them to 16-bit WAV before invoking the
    /// CLI (llama-mtmd-cli accepts WAV directly).
    pub fn transcribe(
        &self,
        samples: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let wav = NamedTempFile::with_suffix(".wav").context("create temp wav")?;
        write_wav_f32_mono(wav.path(), samples, sample_rate)
            .context("write samples to temp wav")?;

        let prompt = build_prompt(language);
        let output = self
            .run_cli(wav.path().to_str().unwrap(), &prompt)
            .context("invoke llama-mtmd-cli")?;

        Ok(extract_transcript(&output))
    }

    fn run_cli(&self, wav_path: &str, prompt: &str) -> Result<String> {
        let mut cmd = Command::new(&self.binary);
        cmd.arg("-hf")
            .arg(&self.hf_repo_spec)
            .arg("--audio")
            .arg(wav_path)
            .arg("-p")
            .arg(prompt)
            // Tight memory budget. Without these flags, llama-mtmd-cli runs
            // its "fit params to device memory" auto-tuner and reserves
            // multi-GB of Metal headroom regardless of model size. Handy's
            // workload is short clips with short transcripts, so a 2K
            // context + 256-token batch is plenty; keeping the KV cache on
            // the CPU side frees Metal for the actual weights/activations.
            .arg("-c")
            .arg("2048")
            .arg("-b")
            .arg("256")
            .arg("-ub")
            .arg("256")
            .arg("--no-kv-offload")
            // Don't pass --log-disable: that suppresses the model response
            // too, not just the diagnostic noise. Diagnostic chatter goes
            // to stderr; the transcript ("language X<asr_text>…") is the
            // only thing on stdout, which is what we parse.
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let started = std::time::Instant::now();
        info!(
            "qwen3 llamacpp: spawning `{} -hf {} --audio {}`",
            self.binary.display(),
            self.hf_repo_spec,
            wav_path
        );
        let mut child = cmd.spawn().with_context(|| {
            format!(
                "spawn `{}`; is llama.cpp installed? (brew install llama.cpp)",
                self.binary.display()
            )
        })?;
        let pid = child.id();

        // CRITICAL: drain stdout AND stderr from background threads. llama.cpp
        // emits hundreds of log lines to stderr during model load + weight
        // download progress; piping without reading fills the kernel pipe
        // buffer (~16-64 KB on macOS) and the child then blocks writing
        // stderr, making `try_wait()` return None forever. The reader threads
        // keep both pipes drained so the child can finish.
        let stdout = child.stdout.take().expect("stdout was piped");
        let stderr = child.stderr.take().expect("stderr was piped");
        let stdout_handle = thread::spawn(move || -> std::io::Result<Vec<u8>> {
            let mut buf = Vec::with_capacity(8 * 1024);
            BufReader::new(stdout).read_to_end(&mut buf)?;
            Ok(buf)
        });
        let stderr_handle = thread::spawn(move || -> std::io::Result<String> {
            // Stream each line to Handy's log so the user can see download
            // / load progress in the log file in real time.
            let mut all = String::new();
            for line in BufReader::new(stderr).lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => break,
                };
                debug!("[llama-mtmd-cli] {}", line);
                all.push_str(&line);
                all.push('\n');
            }
            Ok(all)
        });

        // Now wait for the child with a coarse timeout. Because both pipes
        // are being drained by the threads above, the child can run to
        // completion without ever blocking on a full buffer.
        let status = wait_with_timeout(&mut child, Duration::from_secs(TIMEOUT_SECS))
            .with_context(|| format!("llama-mtmd-cli (pid {}) timed out", pid))?;

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| anyhow!("stdout reader thread panicked"))?
            .context("read child stdout")?;
        let stderr_text = stderr_handle
            .join()
            .map_err(|_| anyhow!("stderr reader thread panicked"))?
            .context("read child stderr")?;

        let elapsed = started.elapsed();
        info!(
            "qwen3 llamacpp: cli exited status={} took={}ms",
            status,
            elapsed.as_millis()
        );

        if !status.success() {
            return Err(anyhow!(
                "llama-mtmd-cli failed ({}): {}",
                status,
                tail(&stderr_text, 1200)
            ));
        }

        Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
    }
}

fn wait_with_timeout(
    child: &mut std::process::Child,
    timeout: Duration,
) -> Result<std::process::ExitStatus> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait()? {
            Some(status) => return Ok(status),
            None => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(anyhow!("timed out after {:?}", timeout));
                }
                thread::sleep(Duration::from_millis(200));
            }
        }
    }
}

fn build_prompt(language: Option<&str>) -> String {
    match language {
        Some(lang) if !lang.is_empty() && lang != "auto" => {
            let normalized = normalize_language(lang);
            format!("Transcribe the audio in {}.", normalized)
        }
        _ => DEFAULT_PROMPT.to_string(),
    }
}

/// Pull out the `<asr_text>…</asr_text>` payload (or trailing-after-tag) from
/// llama-mtmd-cli's stdout. The model emits something like:
///
/// ```text
/// language Chinese<asr_text>你好世界
/// ```
///
/// The closing tag is sometimes missing; in that case take everything after
/// the opening tag until EOF or a control-token boundary.
fn extract_transcript(stdout: &str) -> String {
    let trimmed = stdout.trim();
    if let Some(open_idx) = trimmed.find(ASR_OPEN) {
        let after_open = &trimmed[open_idx + ASR_OPEN.len()..];
        let text = match after_open.find(ASR_CLOSE) {
            Some(close_idx) => &after_open[..close_idx],
            None => after_open,
        };
        return text.trim().to_string();
    }
    // No marker — return whole stdout trimmed; downstream filters strip
    // boilerplate so this still degrades gracefully.
    trimmed.to_string()
}

fn write_wav_f32_mono(path: &std::path::Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec).context("WavWriter::create")?;
    for s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * i16::MAX as f32) as i16;
        writer.write_sample(v).context("write_sample")?;
    }
    writer.finalize().context("WavWriter::finalize")?;
    Ok(())
}

/// Map ISO-639-1 / region codes to the full Qwen language name the prompt
/// expects (mirrors the Python sidecar's lookup table).
fn normalize_language(value: &str) -> &str {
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

fn tail(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("…{}", &s[s.len() - max..])
    }
}

/// Locate `llama-mtmd-cli`. Tries PATH first, then Homebrew defaults so a
/// vanilla `brew install llama.cpp` works without shell tweaks.
pub fn find_llama_mtmd_cli() -> Result<PathBuf> {
    if let Ok(p) = which::which("llama-mtmd-cli") {
        return Ok(p);
    }
    for candidate in [
        "/opt/homebrew/bin/llama-mtmd-cli",
        "/usr/local/bin/llama-mtmd-cli",
        "/usr/bin/llama-mtmd-cli",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(anyhow!(
        "`llama-mtmd-cli` not found on PATH. Install llama.cpp: `brew install llama.cpp` \
         (macOS) or grab a release from https://github.com/ggml-org/llama.cpp"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_transcript_with_marker() {
        let stdout = "language Chinese<asr_text>你好世界\n";
        assert_eq!(extract_transcript(stdout), "你好世界");
    }

    #[test]
    fn extract_transcript_with_closing_marker() {
        let stdout = "language English<asr_text>hello world</asr_text>";
        assert_eq!(extract_transcript(stdout), "hello world");
    }

    #[test]
    fn extract_transcript_without_marker_passes_through() {
        let stdout = "just some text\n";
        assert_eq!(extract_transcript(stdout), "just some text");
    }

    #[test]
    fn build_prompt_default_for_auto() {
        assert_eq!(build_prompt(None), "Transcribe the audio.");
        assert_eq!(build_prompt(Some("auto")), "Transcribe the audio.");
        assert_eq!(build_prompt(Some("")), "Transcribe the audio.");
    }

    #[test]
    fn build_prompt_maps_iso_to_full_name() {
        assert_eq!(build_prompt(Some("zh")), "Transcribe the audio in Chinese.");
        assert_eq!(build_prompt(Some("yue")), "Transcribe the audio in Cantonese.");
    }

    #[test]
    fn build_prompt_passes_unknown_through() {
        assert_eq!(
            build_prompt(Some("Sichuan")),
            "Transcribe the audio in Sichuan."
        );
    }

    #[test]
    fn wav_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.wav");
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 / 50.0).sin() * 0.4).collect();
        write_wav_f32_mono(&p, &samples, 16_000).unwrap();
        let reader = hound::WavReader::open(&p).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(reader.duration() as usize, samples.len());
    }
}
