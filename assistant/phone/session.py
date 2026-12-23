"""Сетевой микрофон для обычного VoiceLoop. На каждое подключение — своя очередь и контекст."""

from __future__ import annotations

import queue
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from assistant.actions.closing import phone_dialogs
from assistant.audio.vad import SegmenterSettings, SileroVAD, SpeechSegmenter
from assistant.config import AppConfig
from assistant.llm.agent import Agent
from assistant.nlu.normalize import Normalizer
from assistant.phone.server import Send
from assistant.phone.speech import PhoneSpeech
from assistant.pipeline import Pipeline, PipelineResult
from assistant.safety.confirm import Confirmer
from assistant.tts.base import RoutedSpeaker, Speaker, TTSEngine
from assistant.voice import VAD, Transcriber, VoiceLoop, VoiceSettings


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


class PhoneConfirmation:
    """Режим выбирают на ПК. При ручном подтверждении принимаем ответ только на текущий вопрос."""

    def __init__(self, send: Send, timeout: float = 30, *, ask: bool = True) -> None:
        self._send = send
        self._ask = ask
        self._timeout = timeout
        self._lock = threading.Lock()
        self._question = ""
        self._kind = ""
        self._answer: bool | str | None = None
        self._done = threading.Event()
        self._cancelled = False

    @property
    def listening(self) -> bool:
        return bool(self._question)

    @property
    def confirm_powershell(self) -> bool:
        return self._ask

    def reset(self) -> None:
        with self._lock:
            self._cancelled = False

    def confirm_optional(self, question: str) -> bool:
        """Только обычные подтверждения разрешено отключать в настройках ПК."""
        if self._ask:
            return self.confirm(question)
        with self._lock:
            return not self._cancelled

    def confirm(self, question: str) -> bool:
        return self._request("confirm", question) is True

    def choose_save(self, question: str, valid: Callable[[], bool]) -> str:
        answer = self._request("save", question, valid)
        return answer if isinstance(answer, str) else "leave"

    def _request(
        self, kind: str, question: str, valid: Callable[[], bool] | None = None
    ) -> bool | str | None:
        with self._lock:
            if self._cancelled or self._question:
                return None
            self._question = secrets.token_hex(12)
            self._kind = kind
            self._answer = None
            self._done.clear()
            token = self._question
        try:
            self._send({"type": kind, "question": token, "text": question[:3000]})
            deadline = time.monotonic() + self._timeout
            while (left := deadline - time.monotonic()) > 0:
                if self._done.wait(min(left, 0.25) if valid else left):
                    with self._lock:
                        return None if self._cancelled else self._answer
                if valid and not valid():  # например, пользователь уже ответил на ПК
                    break
            return None
        finally:
            with self._lock:
                self._question = self._kind = ""
            self._send({"type": "confirmed", "question": token})

    def answer(self, question: str, yes: bool) -> None:
        self._accept("confirm", question, yes is True)

    def save_answer(self, question: str, choice: str) -> None:
        if choice in ("save", "discard", "leave"):
            self._accept("save", question, choice)

    def _accept(self, kind: str, question: str, value: str | bool) -> None:
        with self._lock:
            if self._kind == kind and question == self._question and not self._done.is_set():
                self._answer = value
                self._done.set()

    def withdraw(self) -> None:
        """Снять только текущий вопрос при паузе или уточнении, сохранив сам сеанс."""
        with self._lock:
            self._answer = None
            self._done.set()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._answer = None
            self._done.set()


class PhoneSession:
    """Первый запрос — только PCM. Уточнения привязаны к текущей задаче и сеансу."""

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
        desktop_engine: TTSEngine | None = None,
    ) -> None:
        self._send = send
        self._config = config
        self._on_result = on_result
        self._routed = routed
        self._make_agent = make_agent
        self._mic = Microphone()
        self._speech = PhoneSpeech(self._emit, config, desktop_engine)
        cfg = config()
        self._confirmation = PhoneConfirmation(self._emit, ask=cfg.general.confirm_phone_actions)
        self._pipeline = desktop.for_phone(self._speech)
        self._turn = 0
        self._live_controls = False
        self._pipeline.live.on_change = self._task_view
        self._pipeline.live.on_interrupt = self._task_interrupt
        self._save_choices = False
        self._active = False
        self._recording = False
        self._interrupted = threading.Event()
        self._cancelled = threading.Event()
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
            on_live_start=self._pipeline.begin_live,
            live_session=self._pipeline.live,
        )
        self._loop.start()

    @property
    def active(self) -> bool:
        return self._active or self._speech.speaking

    @property
    def screen_mode(self) -> str:
        # В телефон передаётся только название режима, без содержимого экрана.
        cfg = self._config()
        if cfg.general.dry_run:
            return "off"
        return cfg.llm.live_screen_mode if self._loop.live else cfg.llm.screen_mode

    def refresh_screen(self) -> None:
        """Сразу обновляем предупреждение на телефоне, в том числе между репликами."""
        self._sync_screen()
        if not self._closed:
            # Тот же формат, что у периодической проверки связи. Данные окна не передаём.
            self._send({"type": "pong", "screen_mode": self.screen_mode})

    def _sync_screen(self) -> None:
        agent = self._pipeline.agent
        if agent is None:
            return
        cfg = self._config().llm
        changed = agent.settings.live_view != cfg.live_view
        if changed or agent.settings.auto_screen != cfg.auto_screen:
            if changed or not cfg.auto_screen:
                self._pipeline.cancel()
            agent.reconfigure(agent.settings.model_copy(update={
                "auto_screen": cfg.auto_screen, "live_view": cfg.live_view,
            }))

    def _emit(self, data: dict[str, Any]) -> None:
        if self._closed:
            return
        if self._interrupted.is_set() and data["type"] not in ("silence", "idle", "confirmed"):
            return
        self._send({**data, "id": self._turn})

    def _task_view(self, view: dict[str, Any]) -> None:
        if self._live_controls and self._active:
            self._emit({"type": "live_task", "task": view})

    def _task_interrupt(self, action: str) -> None:
        if action in ("stop", "steer", "pause"):
            self._confirmation.withdraw()
        self._speech.stop()

    def control(self, message: dict[str, Any]) -> None:
        kind, turn = message["type"], message.get("id")
        if kind not in ("listen", "stop", "played", "answer", "save_answer", "audio", "live_control"):
            raise ValueError("Неподдерживаемое сообщение")
        if type(turn) is not int or not 1 <= turn < 2**31:
            raise ValueError("Нужен номер сеанса")
        if kind == "listen":
            mode = message.get("mode")
            if self._active or turn <= self._turn or mode not in ("once", "live"):
                raise ValueError("Неверное начало сеанса")
            self._live_controls = message.get("live_controls") is True
            live_mode = message.get("live_mode", "act")
            if (not self._live_controls and live_mode != "act") or not self._pipeline.live.select(live_mode):
                raise ValueError("Неверный режим задач Live")
            self._speech.stop()
            self._turn = turn
            self._save_choices = message.get("save_choices") is True
            self._interrupted.clear()
            self._cancelled.clear()
            self._confirmation.reset()
            self._pipeline.set_agent(self._make_agent(self._speech))
            self._sync_screen()
            self._active = True
            self._loop.set_live_timeout(self._config().voice.live_timeout)
            # Старые клиенты не показывают смену режима. У них «Команда» всегда однократная.
            self._loop.set_live_by_voice(message.get("voice_live") is True)
            if mode == "live":
                self._loop.start_live()
            else:
                self._loop.push_to_talk()
        elif turn != self._turn:
            return  # запоздалый ответ или остановка предыдущего сеанса
        elif kind == "stop":
            self.interrupt()
        elif kind == "live_control" and self._live_controls:
            if not self._active or self._interrupted.is_set():
                return
            request, action = message.get("task"), message.get("action")
            index, text = message.get("index", 0), message.get("text", "")
            if (
                type(index) is not int or not isinstance(text, str) or len(text) > 1000
                or not isinstance(request, str) or action not in ("pause", "resume", "next", "steer", "stop")
            ):
                raise ValueError("Неверная команда управления задачей")
            # Запоздавшие нажатия (в том числе повторное «Дальше») ничего не запускают.
            if not self._pipeline.live.control(request, action, index=index, text=text):
                self._task_view(self._pipeline.live.snapshot())
        elif kind == "played" and type(message.get("utterance")) is int:
            self._speech.played(message["utterance"])
        elif kind == "audio" and type(message.get("utterance")) is int and type(message.get("part")) is int:
            self._speech.request(message["utterance"], message["part"])
        elif kind == "answer" and type(message.get("yes")) is bool:
            self._confirmation.answer(message.get("question", ""), message["yes"])
        elif kind == "save_answer" and self._save_choices and isinstance(message.get("choice"), str):
            self._confirmation.save_answer(message.get("question", ""), message["choice"])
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
        self._speech.close()
        self._loop.close(timeout=0)

    def _handle(self, text: str, confirmer: Confirmer | None) -> PipelineResult | None:
        if self._interrupted.is_set() or self._cancelled.is_set():
            return None
        self._emit({"type": "processing"})
        try:
            choose = self._confirmation.choose_save if self._save_choices else None
            with self._routed.reply_to(self._speech), phone_dialogs(choose, self._cancelled):
                # Оба режима телефона используют правила экрана и контекст Live.
                return self._pipeline.handle_text(
                    text, "phone", confirmer, live=True, interrupted=self._cancelled,
                    interactive=self._loop.live,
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
            live = self._loop.live
            self._recording = not self._interrupted.is_set() and (live or state != "recognizing")
            self._emit({"type": state, "live": live, "screen_mode": self.screen_mode})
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
