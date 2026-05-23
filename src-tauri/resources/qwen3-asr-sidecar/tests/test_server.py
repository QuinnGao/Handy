"""End-to-end HTTP tests for the sidecar.

The real Qwen3 model is mocked via `fake_asr` so these tests run in <1 s
without GPUs or downloads.
"""
from __future__ import annotations

import pytest


@pytest.fixture
def client(fake_asr):
    from fastapi.testclient import TestClient

    import server

    return TestClient(server.app)


def test_health_reports_not_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["service"] == "qwen3-asr"
    assert "device" in body
    assert "model" in body


def test_models_lists_qwen3(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert any(m["id"] == "qwen3-asr" for m in data)


def test_transcribe_json_default(client, fake_asr):
    from tests.conftest import make_wav_bytes

    wav = make_wav_bytes([0.1, -0.1, 0.2, -0.2, 0.0] * 32, sample_rate=16_000)
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"language": "zh"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == "你好世界"
    assert body["language"] == "Chinese"
    assert fake_asr.last_language == "Chinese"  # mapped via _LANG_MAP


def test_transcribe_text_response_format(client):
    from tests.conftest import make_wav_bytes

    wav = make_wav_bytes([0.0] * 1600)
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"language": "zh", "response_format": "text"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert resp.text == "你好世界"


def test_transcribe_rejects_empty_file(client):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


def test_transcribe_rejects_bad_audio(client):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("bad.wav", b"not actually audio", "audio/wav")},
    )
    assert resp.status_code == 400


def test_unknown_response_format(client):
    from tests.conftest import make_wav_bytes

    wav = make_wav_bytes([0.0] * 1600)
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "srt"},
    )
    assert resp.status_code == 400
