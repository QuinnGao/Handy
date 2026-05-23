"""
Shared fixtures for sidecar pytest. Designed to run WITHOUT torch installed —
we monkeypatch the lazy model loader so the test process never imports
heavyweight ML libraries.
"""
from __future__ import annotations

import io
import sys
import types
import wave
from pathlib import Path

import pytest


# Make the sidecar source dir importable as `server`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class _FakeResult:
    def __init__(self, text: str, language: str | None) -> None:
        self.text = text
        self.language = language


class _FakeASR:
    def __init__(self, text: str = "你好世界", language: str = "Chinese") -> None:
        self._text = text
        self._language = language
        self.last_audio = None
        self.last_language = None

    def transcribe(self, audio, language=None):
        # Capture inputs so tests can assert on them.
        self.last_audio = audio
        self.last_language = language
        return [_FakeResult(self._text, self._language)]


@pytest.fixture
def fake_asr(monkeypatch):
    """Patch `server.get_asr` to return a fake transcriber and prevent imports
    of torch / qwen_asr."""

    # Pre-seed the import cache with stubs so `import torch` and friends in
    # server.py don't blow up when the test runs.
    if "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.float16 = "float16"  # type: ignore[attr-defined]
        torch_stub.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        torch_stub.dtype = type("dtype", (), {})  # type: ignore[attr-defined]

        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        class _MpsBackend:
            @staticmethod
            def is_available() -> bool:
                return False

        class _Backends:
            mps = _MpsBackend()

        torch_stub.cuda = _Cuda()  # type: ignore[attr-defined]
        torch_stub.backends = _Backends()  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_stub

    # We rely on real `soundfile` + `numpy` from requirements-test.txt so
    # that server.py's `audio.ndim` / `audio.mean(axis=1)` paths work.

    import server  # noqa: WPS433

    fake = _FakeASR()
    monkeypatch.setattr(server, "get_asr", lambda: fake)
    return fake


def make_wav_bytes(samples: list[float], sample_rate: int = 16_000) -> bytes:
    """Return raw WAV bytes for a 16-bit mono PCM clip."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        ints = [max(-32768, min(32767, int(s * 32767))) for s in samples]
        import struct

        wf.writeframes(struct.pack("<" + "h" * len(ints), *ints))
    return buf.getvalue()
