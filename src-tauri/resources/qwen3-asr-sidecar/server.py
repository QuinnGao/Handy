"""
OpenAI-compatible HTTP sidecar for Qwen3-ASR.

Wraps:
  - Qwen/Qwen3-ASR-1.7B (speech recognition, 30 languages + 22 Chinese dialects)

Exposes:
  POST /v1/audio/transcriptions   OpenAI Whisper-compatible STT
  GET  /v1/models                 List served models
  GET  /health                    Liveness + load state

Default port 8801. Apple Silicon (MPS), CUDA, CPU auto-detected.
Model loads lazily on first request (set QWEN3_PRELOAD=1 to load at boot).
"""

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any, Optional

import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOG = logging.getLogger("qwen3-asr-sidecar")


# ─────────────────────────────────────────────────────────────────────────────
# Device + dtype selection
# ─────────────────────────────────────────────────────────────────────────────

def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    LOG.warning("no CUDA or MPS — falling back to CPU (will be very slow)")
    return "cpu"


def _pick_dtype(device: str) -> torch.dtype:
    # MPS bfloat16 support is incomplete in PyTorch 2.x; float16 is safe.
    if device.startswith("mps") or device == "cpu":
        return torch.float16
    return torch.bfloat16


DEVICE = os.environ.get("QWEN3_DEVICE") or _pick_device()
DTYPE = _pick_dtype(DEVICE)
MODEL_ID = os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
PRELOAD = os.environ.get("QWEN3_PRELOAD", "0") == "1"

LOG.info(
    "config device=%s dtype=%s model=%s preload=%s",
    DEVICE, DTYPE, MODEL_ID, PRELOAD,
)


# ─────────────────────────────────────────────────────────────────────────────
# Model registry — lazy, single-instance, thread-safe
# ─────────────────────────────────────────────────────────────────────────────

_lock = threading.Lock()
_asr: Optional[Any] = None


def get_asr() -> Any:
    global _asr
    if _asr is not None:
        return _asr
    with _lock:
        if _asr is None:
            LOG.info("loading ASR %s on %s (%s)", MODEL_ID, DEVICE, DTYPE)
            from qwen_asr import Qwen3ASRModel
            _asr = Qwen3ASRModel.from_pretrained(
                MODEL_ID,
                dtype=DTYPE,
                device_map=DEVICE,
                max_inference_batch_size=8,
                max_new_tokens=512,
            )
            LOG.info("ASR loaded")
    return _asr


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="qwen3-asr-sidecar", version="0.1.0")


@app.on_event("startup")
def _maybe_preload() -> None:
    if PRELOAD:
        LOG.info("QWEN3_PRELOAD=1 — preloading model")
        try:
            get_asr()
        except Exception:
            LOG.exception("preload failed; model will retry on first request")


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "service": "qwen3-asr",
        "device": DEVICE,
        "dtype": str(DTYPE),
        "loaded": _asr is not None,
        "model": MODEL_ID,
    }


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": "qwen3-asr", "object": "model", "owned_by": "qwen"}],
    }


# Map ISO 639-1 codes to Qwen3 full-name vocabulary.
_LANG_MAP = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
    "yue": "Cantonese", "fr": "French", "de": "German", "es": "Spanish",
    "pt": "Portuguese", "it": "Italian", "ru": "Russian", "ar": "Arabic",
    "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
}


def _normalize_language(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return _LANG_MAP.get(value.lower(), value)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("qwen3-asr"),            # noqa: ARG001 — OpenAI compat
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),        # noqa: ARG001 — placeholder
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None), # noqa: ARG001 — OpenAI compat
):
    """Whisper-compatible: multipart upload, returns text or json."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty audio file")

    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"could not decode audio: {e}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    asr = get_asr()
    lang = _normalize_language(language)

    try:
        results = asr.transcribe(audio=(audio, sr), language=lang)
    except Exception as e:
        LOG.exception("ASR transcribe failed")
        raise HTTPException(status_code=500, detail=f"transcribe failed: {e}")

    if not results:
        text, detected = "", None
    else:
        first = results[0]
        text = getattr(first, "text", "") or ""
        detected = getattr(first, "language", None)

    LOG.info("stt sr=%d samples=%d -> lang=%s chars=%d", sr, len(audio), detected, len(text))

    if response_format in ("text", "txt"):
        return Response(content=text, media_type="text/plain")
    if response_format in ("srt", "vtt"):
        raise HTTPException(
            status_code=400,
            detail=f"response_format='{response_format}' not yet supported",
        )
    return {"text": text, "language": detected}
