"""Ответы для привязанного телефона. ПК синтезирует речь без доступа к звуковому выходу."""

from __future__ import annotations

import base64
import logging
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from assistant.config import AppConfig, TtsConfig
from assistant.phone.server import Send
from assistant.tts.base import TTSEngine, split_sentences
from assistant.tts.engines import configured_engine

log = logging.getLogger(__name__)
# 32 КиБ PCM после base64 вместе с JSON помещаются в один ответ TLS (64 КиБ).
CHUNK = 32768
MAX_SECONDS = 60
LOCAL_MODEL = "ru_RU-dmitri-medium.onnx"


def _local(tts: TtsConfig) -> bool:
    return tts.engine == "piper" and tts.piper_voice.name == LOCAL_MODEL


def _voice_label(tts: TtsConfig) -> str:
    """На телефон идут только понятные названия. Пути, инструкции и адреса API остаются на ПК."""
    from assistant.tts.edge_tts import EDGE_VOICES
    from assistant.tts.silero_tts import SILERO_SPEAKERS
    from assistant.tts.yandex_tts import YANDEX_VOICES

    if tts.engine == "openai":
        return "OpenAI · " + tts.openai_voice[:40].capitalize()
    if tts.engine == "sapi":
        return "Windows"
    if tts.engine == "piper":
        return "Piper · Дмитрий" if _local(tts) else "Piper"
    provider, voices, key = {
        "silero": ("Silero", SILERO_SPEAKERS, tts.silero_speaker),
        "edge": ("Microsoft", EDGE_VOICES, tts.edge_voice),
        "yandex": ("Яндекс", YANDEX_VOICES, tts.yandex_voice),
    }[tts.engine]
    name = dict(voices).get(key, "").partition(" — ")[0]
    return f"{provider} · {name}" if name else provider


@dataclass
class _Reply:
    text: str
    config: AppConfig
    part: int = 0
    requested: bool = False
    stream: Iterator[dict[str, Any]] | None = None


class PhoneSpeech:
    """Сначала только текст. Телефон запрашивает по одному блоку звука, если динамик включён.

    Запрос ссылается только на уже отправленную фразу. Ни текст, ни настройки сервиса клиент
    не задаёт. Старый APK и выключенный динамик не расходуют платный синтез.
    """

    def __init__(
        self, send: Send, config: Callable[[], AppConfig], desktop_engine: TTSEngine | None = None
    ) -> None:
        self._send = send
        self._config = config
        self._desktop_engine = desktop_engine
        self._serial = 0
        self._pending: dict[int, _Reply] = {}
        self._until = 0.0
        self._lock = threading.Condition()
        self._closed = False
        self._worker: threading.Thread | None = None
        self._engine: TTSEngine | None = None
        self._settings: TtsConfig | None = None

    def _expire(self) -> None:
        if time.monotonic() > self._until:
            self._pending.clear()

    @property
    def playing_text(self) -> str:
        with self._lock:
            self._expire()
            first = next(iter(self._pending.values()), None)
            return first.text if first else ""

    @property
    def speaking(self) -> bool:
        return bool(self.playing_text)

    def say(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._closed:
                return
            self._expire()
            self._serial += 1
            cfg = self._config()
            tts = cfg.tts.model_copy()
            reply = _Reply(text[:3500], cfg.model_copy(update={"tts": tts}))
            self._pending[self._serial] = reply
            self._until = time.monotonic() + 120
            self._send(
                {
                    "type": "say",
                    "utterance": self._serial,
                    "text": reply.text,
                    "pcm": not _local(tts),
                    "speed": tts.rate,
                    "volume": tts.volume,
                    "voice": _voice_label(tts),
                }
            )

    def request(self, number: int, part: int) -> None:
        with self._lock:
            self._expire()
            reply = self._pending.get(number)
            if (
                not reply
                or reply.requested
                or part < 0
                or part != reply.part
                or _local(reply.config.tts)
                or self._closed
            ):
                return
            # Android читает фразы по очереди. Не накапливаем буферы незавершённых фраз.
            if part == 0 and any(r.requested or r.stream is not None for r in self._pending.values()):
                return
            reply.requested = True
            self._until = time.monotonic() + 120
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="phone-tts", daemon=True)
                self._worker.start()
            self._lock.notify()

    def _run(self) -> None:
        try:
            while True:
                with self._lock:
                    self._lock.wait_for(
                        lambda: self._closed or any(r.requested for r in self._pending.values())
                    )
                    if self._closed:
                        return
                    number, reply = next((n, r) for n, r in self._pending.items() if r.requested)
                    if reply.stream is None:
                        reply.stream = self._packets(reply.config, reply.text)
                # Запрос к API и работа с моделями не держат блокировку сеанса.
                packet = next(reply.stream)
                with self._lock:
                    if self._pending.get(number) is reply:
                        self._send({"type": "audio", "utterance": number, "part": reply.part, **packet})
                        reply.requested = False
                        reply.part = -1 if packet["end"] else reply.part + 1
                        if packet["end"]:
                            reply.stream = None
                del reply, packet  # не держим отменённый ответ в памяти в ожидании следующего
        finally:
            self._release_engine()

    def _release_engine(self) -> None:
        close = getattr(self._engine, "close", None)
        self._engine = None
        self._settings = None
        if close:
            close()

    def _synthesize(self, cfg: AppConfig, text: str) -> tuple[np.ndarray, int]:
        from assistant.tts.silero_tts import SileroTTS

        tts = cfg.tts
        if self._settings != tts:
            self._release_engine()
        if tts.engine == "silero" and isinstance(self._desktop_engine, SileroTTS):
            # Silero уже загружен, speak сам сериализует запросы. Процесс принадлежит ПК.
            return self._desktop_engine.speak(text, tts.silero_speaker, tts.rate)
        if self._engine is None:
            self._engine = configured_engine(cfg)
            self._settings = tts
        return self._engine.synthesize(text)

    def _packets(self, cfg: AppConfig, text: str) -> Iterator[dict[str, Any]]:
        # Android готовит следующее предложение, пока звучит предыдущее.
        parts = [piece for sentence in split_sentences(text) for piece in textwrap.wrap(sentence, 200)]
        if not parts:
            yield {"fallback": "", "end": True}
            return
        for index, phrase in enumerate(parts):
            try:
                if cfg.tts != self._config().tts:
                    # После смены голоса не отправляем оставшийся текст прежнему провайдеру.
                    yield {"fallback": " ".join(parts[index:]), "end": True}
                    return
                audio, hz = self._synthesize(cfg, phrase)
                if (
                    not 8000 <= hz <= 48000
                    or audio.ndim != 1
                    or not 0 < len(audio) <= hz * MAX_SECONDS
                    or not np.isfinite(audio).all()
                ):
                    raise ValueError("Недопустимый формат речи")
                pcm = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype("<i2").tobytes()
                for start in range(0, len(pcm), CHUNK):
                    yield {
                        "hz": hz,
                        "frames": len(audio),
                        "pcm": base64.b64encode(pcm[start : start + CHUNK]).decode("ascii"),
                        "end": index == len(parts) - 1 and start + CHUNK >= len(pcm),
                    }
            except Exception as exc:
                # Клиенту и в журнал не передаём сообщение провайдера, ключи или адрес API.
                log.warning("Голос %s недоступен для телефона (%s)", cfg.tts.engine, type(exc).__name__)
                yield {"fallback": " ".join(parts[index:]), "end": True}
                return

    def played(self, number: int) -> None:
        with self._lock:
            self._pending.pop(number, None)

    def stop(self) -> None:
        with self._lock:
            if self._pending:
                self._pending.clear()
                self._send({"type": "silence"})

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._pending.clear()
            self._lock.notify_all()

    def play_sound(self, audio: np.ndarray, samplerate: int) -> None:
        pass  # на телефоне состояние записи показывает сама кнопка

    def wait_idle(self, timeout: float | None = None) -> bool:
        return not self.speaking
