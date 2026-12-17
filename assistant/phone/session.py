"""Сетевой микрофон для обычного VoiceLoop. На каждое подключение — своя очередь и контекст."""

from __future__ import annotations

import logging
import queue
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from assistant.audio.vad import SegmenterSettings, SileroVAD, SpeechSegmenter
from assistant.config import AppConfig
from assistant.llm.agent import Agent
from assistant.nlu.normalize import Normalizer
from assistant.phone.server import Send
from assistant.pipeline import Pipeline, PipelineResult
from assistant.safety.confirm import Confirmer
from assistant.tts.base import RoutedSpeaker, Speaker
from assistant.voice import VAD, Transcriber, VoiceLoop, VoiceSettings

log = logging.getLogger(__name__)


class Microphone:
    """Очередь во время распознавания. При переполнении безопаснее оборвать фразу, чем терять слова."""

    def __init__(self) -> None:
        self.blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=250)

    def put(self, pcm: bytes) -> None:
        try:
            self.blocks.put_nowait(np.frombuffer(pcm, dtype="<i2"))
        except queue.Full as exc:
            raise ValueError("Телефон присылает звук слишком быстро") from exc

    def read(self, timeout: float) -> np.ndarray | None:
        try:
            return self.blocks.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        while True:
            try:
                self.blocks.get_nowait()
            except queue.Empty:
                return


class PhoneSpeech:
    """Текст озвучивает локальный синтезатор Android. Телефон сообщает, когда закончил."""

    def __init__(self, send: Send) -> None:
        self._send = send
        self._serial = 0
        self._pending: dict[int, str] = {}
        self._until = 0.0
        self._lock = threading.Lock()

    @property
    def playing_text(self) -> str:
        with self._lock:
            if time.monotonic() > self._until:
                self._pending.clear()
            return next(iter(self._pending.values()), "")

    @property
    def speaking(self) -> bool:
        return bool(self.playing_text)

    def say(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._serial += 1
            self._pending[self._serial] = text[:3500]
            self._until = time.monotonic() + 120
            self._send({"type": "say", "utterance": self._serial, "text": text[:3500]})

    def played(self, number: int) -> None:
        with self._lock:
            self._pending.pop(number, None)

    def stop(self) -> None:
        with self._lock:
            if self._pending:
                self._pending.clear()
                self._send({"type": "silence"})

    def play_sound(self, audio: np.ndarray, samplerate: int) -> None:
        pass  # на телефоне состояние записи показывает сама кнопка

    def wait_idle(self, timeout: float | None = None) -> bool:
        return not self.speaking


class PhoneConfirmation:
    """Режим выбирают на ПК. При ручном подтверждении принимаем ответ только на текущий вопрос."""

    def __init__(self, send: Send, timeout: float = 30, *, ask: bool = True) -> None:
        self._send = send
        self._ask = ask
        self._timeout = timeout
        self._lock = threading.Lock()
        self._question = ""
        self._answer = False
        self._done = threading.Event()
        self._cancelled = False

    @property
    def listening(self) -> bool:
        return bool(self._question)

    def reset(self) -> None:
        with self._lock:
            self._cancelled = False

    def confirm(self, question: str) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            # Сеанс создан после проверки привязки. Запрещённые шаги исполнитель
            # отсекает до обращения сюда, и телефон не может менять режим по сети.
            if not self._ask:
                return True
            self._question = secrets.token_hex(12)
            self._answer = False
            self._done.clear()
            self._send({"type": "confirm", "question": self._question, "text": question[:3000]})
        answered = self._done.wait(self._timeout)
        with self._lock:
            self._send({"type": "confirmed", "question": self._question})
            self._question = ""
            return answered and self._answer and not self._cancelled

    def answer(self, question: str, yes: bool) -> None:
        with self._lock:
            if self._question and question == self._question and not self._done.is_set():
                self._answer = yes is True
                self._done.set()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._answer = False
            self._done.set()


class PhoneSession:
    """Клиент не задаёт текст команды. Только PCM, управление записью и ответ на подтверждение."""

    def __init__(
        self,
        send: Send,
        config: Callable[[], AppConfig],
        desktop: Pipeline,
        routed: RoutedSpeaker,
        make_agent: Callable[[Speaker], Agent | None],
        stt: Transcriber,
        *,
        on_result: Callable[[PipelineResult], None] | None = None,
        vad: VAD | None = None,
    ) -> None:
        self._send = send
        self._config = config
        self._on_result = on_result
        self._routed = routed
        self._make_agent = make_agent
        self._mic = Microphone()
        self._speech = PhoneSpeech(self._emit)
        cfg = config()
        self._confirmation = PhoneConfirmation(self._emit, ask=cfg.general.confirm_phone_actions)
        self._pipeline = desktop.for_phone(self._speech)
        self._turn = 0
        self._active = False
        self._recording = False
        self._interrupted = threading.Event()
        self._cancelled = threading.Event()
        self._live = False
        self._closed = False
        voice = cfg.voice
        self._loop = VoiceLoop(
            source=self._mic,
            vad=vad or SileroVAD(),
            segmenter=SpeechSegmenter(
                SegmenterSettings(
                    threshold=voice.vad_threshold,
                    neg_threshold=max(0.05, voice.vad_threshold - 0.15),
                    min_silence_ms=voice.min_silence_ms,
                    max_seconds=voice.max_phrase_seconds,
                )
            ),
            spotter=None,
            stt=stt,
            handle_text=self._handle,
            speech=self._speech,
            normalizer=Normalizer(cfg.wake_words, cfg.matcher.filler_words),
            wake_names=cfg.wake_words,
            settings=VoiceSettings(
                wake_word=False,
                followup_seconds=0,
                live_timeout=voice.live_timeout,
                listen_timeout=voice.listen_timeout,
                live_beam_size=cfg.stt.live_beam_size,
                allow_live_by_voice=False,
                live_empty_reads=80,  # даём Android запустить AudioRecord после подтверждения ПК
                max_phrase_seconds=voice.max_phrase_seconds,
            ),
            status=self,
            confirmer=self._confirmation,
            on_stop=self._cancel,
            on_barge=self._cancel,
        )
        self._loop.start()

    @property
    def active(self) -> bool:
        return self._active or self._speech.speaking

    def _emit(self, data: dict[str, Any]) -> None:
        if self._closed:
            return
        if self._interrupted.is_set() and data["type"] not in ("silence", "idle", "confirmed"):
            return
        self._send({**data, "id": self._turn})

    def control(self, message: dict[str, Any]) -> None:
        kind, turn = message["type"], message.get("id")
        if kind not in ("listen", "stop", "played", "answer"):
            raise ValueError("Неподдерживаемое сообщение")
        if type(turn) is not int or not 1 <= turn < 2**31:
            raise ValueError("Нужен номер сеанса")
        if kind == "listen":
            mode = message.get("mode")
            if self._active or turn <= self._turn or mode not in ("once", "live"):
                raise ValueError("Неверное начало сеанса")
            self._speech.stop()
            self._turn = turn
            self._live = mode == "live"
            self._interrupted.clear()
            self._cancelled.clear()
            self._confirmation.reset()
            self._pipeline.set_agent(self._make_agent(self._speech))
            self._active = True
            self._loop.set_live_timeout(self._config().voice.live_timeout)
            if self._live:
                self._loop.start_live()
            else:
                self._loop.push_to_talk()
        elif turn != self._turn:
            return  # запоздалый ответ или остановка предыдущего сеанса
        elif kind == "stop":
            self.interrupt()
        elif kind == "played" and type(message.get("utterance")) is int:
            self._speech.played(message["utterance"])
        elif kind == "answer" and type(message.get("yes")) is bool:
            self._confirmation.answer(message.get("question", ""), message["yes"])
        else:
            raise ValueError("Неподдерживаемое сообщение")

    def audio(self, turn: int, pcm: bytes) -> None:
        if turn == self._turn and self._recording and not self._confirmation.listening:
            self._mic.put(pcm)

    def _cancel(self) -> None:
        self._cancelled.set()
        self._pipeline.stop()
        self._confirmation.cancel()

    def interrupt(self) -> None:
        self._interrupted.set()
        self._recording = False
        self._cancel()
        self._loop.interrupt()
        self._mic.flush()

    def close(self) -> None:
        self._closed = True
        self.interrupt()
        self._loop.close(timeout=0)

    def _handle(self, text: str, confirmer: Confirmer | None) -> PipelineResult | None:
        if self._interrupted.is_set() or self._cancelled.is_set():
            return None
        self._emit({"type": "processing"})
        try:
            with self._routed.reply_to(self._speech):
                # В обоих режимах телефона экран разрешается только на одну явную просьбу.
                return self._pipeline.handle_text(
                    text, "phone", confirmer, live=True, interrupted=self._cancelled
                )
        except Exception:
            self._emit({"type": "error", "text": "Не удалось выполнить команду. Проверьте журнал на ПК."})
            raise

    def voice_status(self, state: str, detail: str = "") -> None:
        if state == "idle":
            self._recording = False
            self._active = False
            self._emit({"type": "idle", "cancelled": self._cancelled.is_set()})
        elif state in ("listening", "capturing", "recognizing"):
            self._recording = not self._interrupted.is_set() and (self._live or state != "recognizing")
            self._emit({"type": state})
        elif state == "recognized" and not self._interrupted.is_set():
            # Перебивание отменяет предыдущую фразу, следующей нужен новый вопрос и своя отмена.
            self._cancelled.clear()
            self._confirmation.reset()
            self._emit({"type": "heard", "text": detail[:3000]})

    def voice_result(self, result: PipelineResult) -> None:
        if self._on_result is not None:
            self._on_result(result)
        if result.stopped:
            return
        reply = result.reply or ("Готово" if result.ok else "Не удалось выполнить команду")
        self._emit({"type": "result", "ok": result.ok, "text": reply[:8000]})
