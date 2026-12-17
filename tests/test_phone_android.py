"""Сквозная проверка от QR Windows до аудиозаписи Android. Запуск описан в android/README.md."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant.config import AppConfig
from assistant.phone import server
from assistant.phone.access import Access, pairing_image
from assistant.phone.server import PhoneServer
from assistant.phone.session import PhoneSession
from assistant.tts.base import RoutedSpeaker
from tests.conftest import wait_until
from tests.test_pipeline import build
from tests.voice_fakes import FakeSTT, FakeVAD, blocks, silence, speech

pytestmark = pytest.mark.skipif(
    os.environ.get("JARVIS_ANDROID_E2E") != "1", reason="нужен эмулятор с установленным тестовым APK"
)


def test_android_wifi_tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pc, speaker, actions = build(tmp_path)
    local = SimpleNamespace(name="loop", address="127.0.0.1", accepts=lambda peer: peer == "127.0.0.1")
    monkeypatch.setattr(server, "interfaces", lambda: [local])
    cfg = AppConfig()
    gate = Access()
    stt = FakeSTT({5211: "Громкость на сорок", 5212: "Который час?", 5214: "Выключи компьютер"})
    counter = 0
    played: list[int] = []
    sessions: list[PhoneSession] = []

    def make(send: Any) -> PhoneSession:
        session = PhoneSession(
            send, lambda: cfg, pc, RoutedSpeaker(speaker), lambda out: None, stt, vad=FakeVAD()
        )
        sessions.append(session)
        if len(sessions) == 1:
            # Эмулятор отдаёт тишину. Дожидаемся настоящих кадров AudioRecord от приложения
            # и подставляем тестовую речь. Во втором соединении тестовый PCM генерирует сам Android.
            receive = session.audio
            control = session.control

            def record_playback(message: dict[str, Any]) -> None:
                if message["type"] == "played":
                    played.append(message["utterance"])
                control(message)

            monkeypatch.setattr(session, "control", record_playback)

            def audio(turn: int, pcm: bytes) -> None:
                nonlocal counter
                counter += 1
                if counter == 3:
                    for part in blocks(np.concatenate([speech(5212, 736), silence(850)])):
                        receive(turn, part.tobytes())
                else:
                    receive(turn, pcm)

            monkeypatch.setattr(session, "audio", audio)
        return session

    host = PhoneServer(gate, make)
    host.enable(local.address)
    try:
        # Только стандартный шлюз эмулятора к loopback, без прослушивания локальной сети.
        code = pairing_image(gate.issue("10.0.2.2")).split(",")[1].translate(str.maketrans("+/", "-_"))
        result = subprocess.run(
            [
                "adb",
                "shell",
                "am",
                "instrument",
                "-w",
                "-e",
                "class",
                "ru.tymaxiss.jarvis.PhoneTest",
                "-e",
                "qr",
                code,
                "ru.tymaxiss.jarvis.debug.test/androidx.test.runner.AndroidJUnitRunner",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=930,
        )
        assert "OK (1 test)" in result.stdout, result.stdout + result.stderr
        assert counter >= 3
        assert played == [1]
        assert wait_until(lambda: not host.status()["connected"])
        assert len(sessions) == 2
        # В тестовом наборе «выключи компьютер» помечено confirm: true и вызывает безопасный get_time.
        assert actions == ["time", "volume:40", "time", "time"] and not speaker.said
    finally:
        host.disable(forget=True)
