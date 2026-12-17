"""Синтез речи для телефона без звукового устройства и внешней сети."""

from __future__ import annotations

import base64
import json
import queue
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import numpy as np
import openai
import pytest

from assistant.config import AppConfig
from assistant.phone import speech as phone_speech
from assistant.phone.speech import PhoneSpeech
from assistant.tts.silero_tts import SileroTTS


def test_expired_reply_cannot_trigger_paid_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppConfig()
    cfg.tts.engine = "openai"
    clock = [1.0]
    monkeypatch.setattr(phone_speech, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    messages: list[dict[str, Any]] = []
    with closing(PhoneSpeech(messages.append, lambda: cfg)) as speech:
        speech.say("Ответ.")
        clock[0] += 121
        speech.request(1, 0)
        assert not speech.speaking
        assert [msg["type"] for msg in messages] == ["say"]


@pytest.mark.parametrize("change_provider", [False, True])
def test_openai_packets_and_partial_fallback(monkeypatch: pytest.MonkeyPatch, change_provider: bool) -> None:
    """Настоящий SDK OpenAI с локальным HTTP-транспортом. Нет списаний или реального ключа."""
    cfg = AppConfig()
    cfg.tts.engine = "openai"
    cfg.tts.openai_voice = "marin"
    cfg.tts.rate = 1.3
    requests: list[httpx2.Request] = []
    pcm = np.array([-32768, 0, 1000, 32767], dtype="<i2").tobytes()

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(200, content=pcm, headers={"content-type": "application/octet-stream"})
        return httpx2.Response(401, json={"error": {"message": "internal-test-only"}})

    client = openai.OpenAI
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unusable-test-value")
    messages: queue.Queue[dict[str, Any]] = queue.Queue()
    with httpx2.Client(transport=httpx2.MockTransport(respond)) as http:
        monkeypatch.setattr("openai.OpenAI", lambda **kw: client(**kw, http_client=http))
        with closing(PhoneSpeech(messages.put, lambda: cfg)) as speech:
            speech.say("Первая фраза. Вторая фраза! Конец.")
            assert messages.get(timeout=2)["voice"] == "OpenAI · Marin"
            assert not requests
            speech.request(1, 0)
            first = messages.get(timeout=5)
            assert first["hz"] == 24000 and first["frames"] == 4 and not first["end"]
            assert base64.b64decode(first["pcm"], validate=True) == pcm
            request = requests[0]
            assert request.method == "POST" and request.url.path == "/v1/audio/speech"
            assert request.headers["authorization"] == "Bearer sk-unusable-test-value"
            body = json.loads(request.content)
            assert body["input"] == "Первая фраза." and body["voice"] == "marin"
            assert body["response_format"] == "pcm" and body["speed"] == 1.3
            if change_provider:
                cfg.tts.engine = "piper"
            speech.request(1, 1)
            final = messages.get(timeout=5)
            assert final["end"] and final["fallback"] == "Вторая фраза! Конец."
            assert "internal-test-only" not in str(final)
            assert len(requests) == (1 if change_provider else 2)
            speech.played(1)
            assert not speech.speaking


@pytest.mark.parametrize(
    ("engine", "factory", "label"),
    [
        ("edge", "edge_tts.EdgeTTS", "Microsoft · Дмитрий"),
        ("yandex", "yandex_tts.YandexTTS", "Яндекс · Кирилл"),
        ("sapi", "sapi_tts.SapiTTS", "Windows"),
        ("piper", "piper_tts.PiperTTS", "Piper"),
        ("silero", "silero_tts.silero_engine", "Silero · Айдар"),
    ],
)
def test_selected_engine_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, engine: str, factory: str, label: str
) -> None:
    cfg = AppConfig()
    cfg.tts.engine = engine
    cfg.tts.rate = 1.2
    cfg.tts.piper_voice = Path("models/private/other.onnx")
    cfg.tts.sapi_voice = "private-local-name"
    calls: list[tuple[Any, ...]] = []
    closed = threading.Event()

    class TestEngine:
        def __init__(self, *args: Any) -> None:
            calls.append(args)

        def synthesize(self, text: str) -> tuple[np.ndarray, int]:
            return np.ones(80, dtype=np.float32), 16000

        def close(self) -> None:
            closed.set()

    monkeypatch.setattr(f"assistant.tts.{factory}", TestEngine)
    messages: queue.Queue[dict[str, Any]] = queue.Queue()
    with closing(PhoneSpeech(messages.put, lambda: cfg)) as speech:
        speech.say("Готово.")
        reply = messages.get(timeout=2)
        assert reply["voice"] == label and reply["pcm"] and "private" not in str(reply)
        speech.request(1, 0)
        packet = messages.get(timeout=2)
        assert packet["end"] and packet["hz"] == 16000
        if engine == "silero":
            assert calls[0][0].tts == cfg.tts
        elif engine == "piper":
            assert calls == [(cfg.resolve(cfg.tts.piper_voice), 1.2)]
        else:
            assert calls == [(getattr(cfg.tts, engine + "_voice"), 1.2)]
    assert closed.wait(2)


def test_silero_shares_loaded_desktop_model_but_does_not_close_it(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppConfig()
    cfg.tts.engine = "silero"
    cfg.tts.silero_speaker = "baya"
    cfg.tts.rate = 1.3
    calls: list[tuple[str, str, float]] = []

    def speak(text: str, speaker: str, rate: float) -> tuple[np.ndarray, int]:
        calls.append((text, speaker, rate))
        return np.ones(48, dtype=np.float32), 48000

    model = SileroTTS(Path("unused.pt"), "aidar")
    monkeypatch.setattr(model, "speak", speak)
    monkeypatch.setattr(model, "close", lambda: pytest.fail("the desktop owns this model"))
    messages: queue.Queue[dict[str, Any]] = queue.Queue()
    with closing(PhoneSpeech(messages.put, lambda: cfg, model)) as speech:
        speech.say("Готово.")
        assert messages.get(timeout=2)["voice"] == "Silero · Бая"
        speech.request(1, 0)
        assert messages.get(timeout=2)["hz"] == 48000
        assert calls == [("Готово.", "baya", 1.3)]
