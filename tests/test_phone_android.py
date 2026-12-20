"""Сквозная проверка от QR Windows до аудиозаписи Android. Запуск описан в android/README.md."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant.actions import closing
from assistant.config import AppConfig
from assistant.phone import server
from assistant.phone.access import Access, pairing_image
from assistant.phone.server import PhoneServer
from assistant.phone.session import PhoneSession
from assistant.tts.base import RoutedSpeaker
from tests.closing_fakes import FakeApps
from tests.conftest import wait_until
from tests.test_pipeline import build
from tests.voice_fakes import FakeSTT, FakeVAD, blocks, silence, speech

pytestmark = pytest.mark.skipif(
    os.environ.get("JARVIS_ANDROID_E2E") != "1", reason="нужен эмулятор с установленным тестовым APK"
)


def test_android_wifi_tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    windows = FakeApps(monkeypatch, count=3)
    pc, speaker, actions = build(tmp_path, close_all=closing.close_all_apps)
    local = SimpleNamespace(name="loop", address="127.0.0.1", accepts=lambda peer: peer == "127.0.0.1")
    monkeypatch.setattr(server, "interfaces", lambda: [local])
    cfg = AppConfig()
    cfg.tts.engine = "openai"
    cfg.tts.openai_voice = "marin"
    cfg.tts.rate = 1.15
    cfg.tts.volume = 0.6
    # Настоящий OpenAITTS с локальной заменой только HTTP-клиента. Два пакета PCM.
    calls: list[dict[str, Any]] = []

    def synth(**kwargs: Any) -> Any:
        calls.append(kwargs)
        samples = (np.sin(2 * np.pi * 440 * np.arange(24000) / 24000) * 1200).astype("<i2")
        return SimpleNamespace(read=samples.tobytes)

    monkeypatch.setenv("OPENAI_API_KEY", "test-phone-only")
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kw: SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(create=synth))),
    )
    gate = Access()
    stt = FakeSTT(
        {
            5211: "Громкость на сорок",
            5212: "Который час?",
            5214: "Выключи компьютер",
            5215: "Включи режим диалога",
            5217: "Закрой все программы",
        }
    )
    counter: dict[int, int] = {}
    parts: list[int] = []
    played: list[int] = []
    sessions: list[PhoneSession] = []
    monkeypatch.setattr(server.socket, "gethostname", lambda: f"Jarvis-{len(sessions)}")

    def restart() -> None:
        # Как при перезапуске приложения Windows, с тем же адресом, портом и привязкой.
        host.disable()
        host.enable(local.address)

    def make(send: Any) -> PhoneSession:
        session = PhoneSession(
            send, lambda: cfg, pc, RoutedSpeaker(speaker), lambda out: None, stt, vad=FakeVAD()
        )
        sessions.append(session)
        if len(sessions) == 1:
            # Эмулятор отдаёт тишину. Дожидаемся настоящих кадров AudioRecord от приложения
            # и подставляем тестовую речь. В последнем соединении тестовый PCM генерирует сам Android.
            receive = session.audio
            control = session.control

            def record_playback(message: dict[str, Any]) -> None:
                if message["type"] == "audio":
                    parts.append(message["part"])
                if message["type"] == "played":
                    played.append(message["utterance"])
                    if message["utterance"] == 1:
                        # Сохранённое на ПК изменение сразу обновляет подсказку на телефоне.
                        cfg.llm.auto_screen = False
                        host.refresh_screen()
                control(message)
                if message["type"] == "stop" and message["id"] == 8:
                    threading.Thread(target=restart, daemon=True).start()

            monkeypatch.setattr(session, "control", record_playback)

            def audio(turn: int, pcm: bytes) -> None:
                counter[turn] = counter.get(turn, 0) + 1
                if counter[turn] == 3 and turn in (1, 2, 3, 4, 5, 6, 7):
                    utterance = {1: 5212, 2: 5211, 3: 5214, 4: 5217, 5: 5215, 6: 5214, 7: 5211}[turn]
                    for part in blocks(np.concatenate([speech(utterance, 736), silence(850)])):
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
        assert all(counter[turn] >= 3 for turn in (1, 2, 3, 4, 5, 6, 7))
        assert played == [1, 2, 3, 4, 5, 6, 7]
        assert windows.invocations == [(1001, "Сохранить"), (1002, "Не сохранять")]
        assert parts == [0, 1]
        assert len(calls) == 1 and calls[0]["input"] == "Сейчас 12:00"
        assert calls[0]["voice"] == "marin" and calls[0]["speed"] == 1.15
        assert wait_until(lambda: not host.status()["connected"])
        assert len(sessions) == 3 and not sessions[1].active
        assert actions == ["time", "volume:40", "close_all_apps", "volume:40", "time", "shutdown"]
        assert not speaker.said
    finally:
        host.disable(forget=True)
