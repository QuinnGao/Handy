# openhuman-qwen3-asr-sidecar

OpenAI Whisper-compatible HTTP server wrapping **Qwen/Qwen3-ASR-1.7B**.
Default port **8801**. Designed for Apple Silicon (MPS); CUDA + CPU auto-detected.

Companion: [`openhuman-qwen3-tts-sidecar`](../openhuman-qwen3-tts-sidecar/) — separate
process on port 8802. Split because the `qwen-asr` and `qwen-tts` PyPI packages
hard-pin **different** `transformers` versions and cannot coexist cleanly.

## Endpoints

| Path | Verb | Compatible with |
| --- | --- | --- |
| `/v1/audio/transcriptions` | POST (multipart) | OpenAI Whisper API |
| `/v1/models` | GET | OpenAI list models |
| `/health` | GET | Liveness + load state |

## Setup

```bash
brew install uv sox        # one-time
cd /Users/kungao/doc/openhuman-qwen3-asr-sidecar
bash setup.sh              # uv sync — provisions Python 3.12 + venv + deps
bash start.sh              # uvicorn on 127.0.0.1:8801
```

Or without the wrapper scripts:

```bash
uv sync
uv run --frozen uvicorn server:app --port 8801
```

First request triggers lazy model load (~30 s on MPS first time + ~3.5 GB
download to `~/.cache/huggingface`). Set `QWEN3_PRELOAD=1` to load at boot.

## Configuration

| Env | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8801` | HTTP port |
| `QWEN3_DEVICE` | auto (`mps` / `cuda:0` / `cpu`) | torch device override |
| `QWEN3_ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | HuggingFace model id (or `Qwen/Qwen3-ASR-0.6B` for faster/smaller) |
| `QWEN3_PRELOAD` | `0` | `1` = load model at boot instead of lazily |
| `HF_HOME` | `~/.cache/huggingface` | weight cache location |

## Quick tests

```bash
# Liveness
curl -s http://127.0.0.1:8801/health | jq

# Transcribe a WAV (multipart, OpenAI Whisper-compatible)
curl -s http://127.0.0.1:8801/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F language=zh
# -> {"text":"...", "language":"Chinese"}

# Plain text response
curl -s http://127.0.0.1:8801/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F response_format=text
```

## Supported languages

30 languages including Chinese, English, Cantonese, Japanese, Korean, French,
German, Spanish, Portuguese, Italian, Russian, Arabic, Thai, Vietnamese,
Indonesian, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish,
Czech, Filipino, Persian, Greek, Hungarian, Macedonian, Romanian.

Plus 22 Chinese dialects: Anhui, Dongbei, Fujian, Gansu, Guizhou, Hebei, Henan,
Hubei, Hunan, Jiangxi, Ningxia, Shandong, Shaanxi, Shanxi, Sichuan, Tianjin,
Yunnan, Zhejiang, Cantonese (HK + Guangdong), Wu, Min.

Pass via `-F language=zh` (ISO code) or `-F language=Chinese` (Qwen full name).

## Apple Silicon notes

- vLLM and FlashAttention 2 are CUDA-only — not used here.
- Runs through `transformers` backend with `device_map="mps"` and `float16`.
- Expect roughly 2–4× realtime on M-series first-gen quantization.
- First-time HuggingFace download: ~3.5 GB.
