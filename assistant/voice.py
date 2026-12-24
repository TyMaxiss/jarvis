"""Голосовой цикл: микрофон → активация → фраза → Whisper → команда → ответ.

Состояния:
* idle — ждём имя ассистента (Vosk слушает только во время речи) или горячую клавишу;
* listening — активированы, ждём начала фразы (после имени, клавиши или ответа);
* capturing — идёт фраза, ждём паузу;
* holding — push-to-talk в режиме удержания: пишем, пока клавиши зажаты;
* processing — распознаём и выполняем.

Время в цикле считается по полученному звуку (блоки по 32 мс), а не по часам —
с живым микрофоном это одно и то же, а тесты на записях становятся детерминированными.
В обычном режиме во время озвучки слышен только «стоп». В режиме Live новая
фраза прерывает ответ, а сама продолжается с первого звука. Короткий сигнал
«слушаю» — исключение: команду часто начинают говорить, не дождавшись его конца.

«Стоп» / «отмена» (STOP_PHRASES, можно с именем) останавливают ассистента в любом состоянии:
* пока выполняется задача (голосовая — в отдельном потоке, из текста — в конвейере) и пока
  ассистент говорит, слушаются только они: Vosk со своей грамматикой, решение в конце фразы;
  поверх речи ассистента (колонки) засчитывается и «Джарвис, стоп» посреди фразы — если Vosk
  его расслышал: без подавления эха голос ассистента обычно заглушает «стоп»;
* в ожидании команды и продолжения стоп-фразу распознаёт Whisper, и она не уходит в конвейер;
* «Джарвис, стоп» в покое Vosk слышит сразу, без Whisper.
Кнопка на главной и Ctrl+Alt+Q останавливают через interrupt() — и фразу, которая ещё
распознаётся.

Команда — только то, что сказано после имени: «Слушай, Маша, пойдём. Джарвис, открой ютуб» —
это «Открой ютуб». Звук до имени (по времени слова у Vosk) не получает Whisper, а текст до
имени отрезается в том, что Whisper распознал.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Protocol

import numpy as np

from assistant.audio.capture import BLOCK_MS, BLOCK_SIZE, SAMPLE_RATE, AudioSource
from assistant.audio.echo import EchoGuard
from assistant.audio.vad import SegmentEvent, SpeechSegmenter
from assistant.audio.wakeword import SpotResult
from assistant.live.task import LiveSession, LiveTask
from assistant.nlu.names import skeleton
from assistant.nlu.normalize import Normalizer, basic_clean
from assistant.nlu.stop import STOP_PHRASES, is_stop_phrase
from assistant.safety.confirm import Confirmer
from assistant.stt.whisper_stt import Transcript

log = logging.getLogger(__name__)

# После окончания речи ассистента ещё немного не слушаем: эхо и реверберация.
_ECHO_GUARD_MS = 300
# В Live пауза короче, обычное прослушивание и подтверждения от этого не меняются.
_LIVE_PAUSE_MS = 420
_LIVE_START = frozenset(
    {
        "включи режим диалога",
        # Два наблюдавшихся варианта Whisper. Сравнение только с целой фразой.
        "включи в режим диалога",
        "включив режим диалога",
        "начни диалог",
        "включи диалог",
        "включи лайв",
        "включи live",
        "включи лайв режим",
        "включи live режим",
        "включи режим лайв",
        "включи режим live",
        "включи полулайв",
        "включи полу лайв",
    }
)
_LIVE_END = frozenset(
    {
        "выключи режим диалога",
        "заверши диалог",
        "закончи диалог",
        "выключи диалог",
        "выключи лайв",
        "выключи live",
        "выключи лайв режим",
        "выключи live режим",
        "выключи режим лайв",
        "выключи режим live",
        "выключи полулайв",
        "выключи полу лайв",
    }
)
# Сколько звука до имени (по времени слова у Vosk) всё же отдать Whisper: Vosk отмечает начало
# слова с точностью ~0,1 с, а обрезанное начало имени Whisper не узнал бы.
_NAME_LEAD_S = 0.4
_WORD_RE = re.compile(r"\w+")
_LEADING_PUNCT = " \t\n,.!?;:…—–-\"'«»()"
# Сколько после начала сигнала «слушаю» ещё может длиться его воспроизведение (задержка вывода).
_CHIME_MARGIN_MS = 500
# Слова-приманки, похожие на «стоп» по звучанию: их нет в грамматике стоп-слов. Калибровка
# на 4 голосах Piper: без них «стоп» слышен в 30 случаях из 40 вместо 28, ложных
# срабатываний на 148 обычных фразах и ответах ассистента — ноль, как и с ними.
# Совсем без приманок — 24 ложных. С этой грамматикой одиночное «Стоп.» эталонного голоса
# слышно с уверенностью 1.00 (раньше Vosk слышал «тот»).
STOP_SOUNDALIKES = ("то", "тот", "это", "этот", "что", "кто", "вот", "как", "сам", "там", "тут", "так",
                    "потом", "пока")  # fmt: skip
_VOWELS = frozenset("аеёиоуыэюяaeiouy")


def name_only_limit_ms(name: str) -> int:
    """Самая долгая речь, которую ещё можно считать одним именем без команды.

    «Джарвис» (2 слога) звучит ~0,5–0,7 с, предел — 800 мс; на каждый слог длинного
    имени — ещё 250 мс. Речь длиннее предела отправляется в Whisper.
    """
    syllables = sum(1 for char in name.lower() if char in _VOWELS)
    return 300 + 250 * max(2, syllables)


class VoiceState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    CAPTURING = "capturing"
    HOLDING = "holding"
    PROCESSING = "processing"


class StatusSink(Protocol):
    """Куда сообщать о состоянии (консоль, а на этапе 4 — оверлей)."""

    def voice_status(self, state: str, detail: str = "") -> None: ...

    def voice_result(self, result: Any) -> None: ...


class SpeechOutput(Protocol):
    """Озвучка, которой управляет голосовой цикл."""

    @property
    def speaking(self) -> bool: ...

    def play_sound(self, audio: np.ndarray, samplerate: int) -> None: ...

    def stop(self) -> None: ...

    def wait_idle(self, timeout: float | None = None) -> bool: ...


class Spotter(Protocol):
    def accept(self, block: np.ndarray) -> SpotResult | None: ...

    def finish(self) -> SpotResult: ...

    def reset(self) -> None: ...


class Dictator(Protocol):
    """Слова фразы по ходу речи (Dictation): accept отдаёт услышанное, когда оно изменилось."""

    def accept(self, block: np.ndarray) -> str | None: ...

    def reset(self) -> None: ...


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, beam_size: int | None = None) -> Transcript: ...


class VAD(Protocol):
    def __call__(self, block: np.ndarray) -> float: ...

    def reset(self) -> None: ...


@dataclass(frozen=True)
class VoiceSettings:
    """Поведение голосового цикла."""

    wake_word: bool = True
    wake_confidence: float = 0.8  # минимальная уверенность Vosk в имени
    stop_confidence: float = 0.8  # минимальная уверенность Vosk в «стоп» / «отмена»
    verify_wake_word: bool = True  # имя должно быть и в тексте от Whisper
    followup_seconds: float = 5.0
    live_timeout: float = 60.0
    live_beam_size: int = 1
    live_empty_reads: int = 10  # отключение микрофона, в интервалах по 100 мс
    allow_live_by_voice: bool = True
    listen_timeout: float = 6.0
    push_to_talk_mode: str = "press"
    max_phrase_seconds: float = 15.0


class VoiceLoop:
    """Голосовой цикл в отдельном потоке.

    Args:
        source: источник звука (микрофон).
        vad: детектор речи.
        segmenter: определение границ фразы.
        spotter: распознаватель имени ассистента (None — только push-to-talk).
        stt: распознавание речи.
        handle_text: обработка фразы (конвейер), принимает текст и способ подтверждения.
            Если у результата handled=False («Не знаю такой команды»), продолжение
            без имени не слушается.
        speech: озвучка (для полудуплекса и сигналов).
        normalizer: чтобы понять, что во фразе было только имя.
        settings: настройки.
        wake_names: имя ассистента и варианты его написания (для Vosk — первое).
        status: куда сообщать о состоянии.
        confirmer: голосовое подтверждение рискованных действий; пока оно слушает ответ
            (свойство listening), цикл не читает микрофон.
        chime: сигнал «слушаю» (звук и частота) или None.
        stop_spotter: распознаватель STOP_PHRASES (и имени: «Джарвис, стоп»), лучше без
            приманок STOP_SOUNDALIKES; None — голосом не прерывается ничего, фраза
            выполняется в потоке цикла.
        on_stop: что ещё сделать по «стоп», кроме остановки речи (прервать задачу).
        on_live_start: отделить новый разговор от контекста прошлой сессии.
        on_barge: отмена текущей задачи при новой реплике в диалоге, без выхода из режима.
        busy: конвейер выполняет задачу не из голоса (текст, горячая клавиша команды) —
            тогда цикл в покое слушает только «стоп».
        dictation: слова фразы по ходу речи для оверлея (сообщаются как partial); None — без них.
    """

    def __init__(
        self,
        source: AudioSource,
        vad: VAD,
        segmenter: SpeechSegmenter,
        spotter: Spotter | None,
        stt: Transcriber,
        handle_text: Callable[[str, Confirmer | None], Any],
        speech: SpeechOutput,
        normalizer: Normalizer,
        settings: VoiceSettings,
        wake_names: list[str] | None = None,
        status: StatusSink | None = None,
        confirmer: Confirmer | None = None,
        chime: tuple[np.ndarray, int] | None = None,
        stop_spotter: Spotter | None = None,
        on_stop: Callable[[], None] | None = None,
        busy: Callable[[], bool] | None = None,
        dictation: Dictator | None = None,
        on_barge: Callable[[], None] | None = None,
        on_live_start: Callable[[], None] | None = None,
        live_session: LiveSession | None = None,
    ) -> None:
        self._source = source
        self._vad = vad
        self._segmenter = self._normal_segmenter = segmenter
        self._live_segmenter = SpeechSegmenter(
            replace(segmenter.settings, min_silence_ms=min(_LIVE_PAUSE_MS, segmenter.settings.min_silence_ms))
        )
        self._live = False
        self._echo = EchoGuard()
        self._playback_texts: tuple[str, ...] = ()
        self._on_barge = on_barge
        self._on_live_start = on_live_start
        self._session = live_session
        self._steering: LiveTask | None = None
        self._spotter = spotter
        self._stt = stt
        self._draft: tuple[np.ndarray, Future[Transcript]] | None = None
        self._handle_text = handle_text
        self._speech = speech
        self._normalizer = normalizer
        self._settings = settings
        names = [basic_clean(n) for n in (wake_names or ["джарвис"]) if basic_clean(n)]
        self._wake_phrase = names[0]
        self._wake_names = frozenset(names)
        self._wake_skeletons = {skeleton(n) for n in names}
        self._name_only_ms = name_only_limit_ms(self._wake_phrase)
        self._heard = SpotResult()
        self._status = status
        self._confirmer = confirmer
        self._chime = chime
        self._stop_spotter = stop_spotter
        self._on_stop = on_stop
        self._busy = busy
        self._dictation = dictation
        self._dictated = ""  # что уже показано из слов текущей фразы
        self._stop_words = frozenset(" ".join((*STOP_PHRASES, self._wake_phrase)).split())
        self._named_stops = [f"{self._wake_phrase} {phrase}" for phrase in STOP_PHRASES]
        self._events: queue.Queue[str] = queue.Queue()
        self._stop_requested = threading.Event()  # кнопка или Ctrl+Alt+Q, пока фраза распознаётся
        self._stopped = threading.Event()
        self._paused = False
        self._thread: threading.Thread | None = None
        self.state = VoiceState.IDLE
        self._clock_ms = 0
        self._deadline_ms = 0
        self._listen_window_ms = 0
        self._mute_until_ms = 0
        self._chime_until_ms = 0
        self._stop_only = False  # ассистент говорит или занят: слушаем только «стоп»
        self._hold_buffer: list[np.ndarray] = []

    # --- Управление (вызывается из потоков горячих клавиш) ---------------------------

    @property
    def live(self) -> bool:
        """Сейчас можно говорить без имени и перебивать ответы."""
        return self._live

    def set_live_timeout(self, seconds: int) -> None:
        """Новый предел тишины вступает в силу без перезапуска микрофона."""
        self._settings = replace(self._settings, live_timeout=seconds)
        self._events.put("live_timeout")

    def set_live_by_voice(self, enabled: bool) -> None:
        """Разрешить фразу включения Live, если клиент умеет показать смену режима."""
        self._settings = replace(self._settings, allow_live_by_voice=enabled)

    def start_live(self) -> None:
        """Начать разговор. Включение действует только до «стоп», паузы или тишины."""
        self._events.put("live")

    def push_to_talk(self) -> None:
        """Нажата клавиша push-to-talk (режим «нажал и говоришь»)."""
        self._events.put("ptt")

    def hold_start(self) -> None:
        """Клавиши push-to-talk зажаты (режим удержания)."""
        self._speech.stop()
        self._events.put("hold_start")

    def hold_end(self) -> None:
        """Клавиши push-to-talk отпущены."""
        self._events.put("hold_end")

    def interrupt(self) -> None:
        """Остановить речь, прослушивание и фразу, которая ещё распознаётся (кнопка, Ctrl+Alt+Q)."""
        self._stop_requested.set()
        self._speech.stop()
        self._events.put("stop")

    def set_paused(self, paused: bool) -> None:
        """Пауза: микрофон не слушается — ни имя, ни горячая клавиша (трей, интерфейс)."""
        if paused and self._live:
            self._stop_requested.set()
            if self._on_stop is not None:
                self._on_stop()
            self._speech.stop()
        self._events.put("pause" if paused else "resume")

    @property
    def paused(self) -> bool:
        """Прослушивание на паузе."""
        return self._paused

    # --- Поток ---------------------------------------------------------------------

    def start(self) -> None:
        """Запускает цикл в фоновом потоке."""
        self._thread = threading.Thread(target=self.run, name="voice", daemon=True)
        self._thread.start()

    def close(self, *, timeout: float = 5) -> None:
        """Останавливает цикл. Сетевой сервер может не ждать окончания распознавания."""
        self._stopped.set()
        if self._live:
            self.interrupt()
            if self._on_barge is not None:
                self._on_barge()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    @property
    def alive(self) -> bool:
        """Поток цикла ещё работает (например, не дождались конца распознавания)."""
        return self._thread is not None and self._thread.is_alive()

    def run(self, stop_when_exhausted: bool = False) -> None:
        """Основной цикл. stop_when_exhausted — для тестов: выйти, когда звук кончился."""
        self._enter_idle()
        empty_reads = 0
        borrowed = False
        while not self._stopped.is_set():
            try:
                if not self._live and not stop_when_exhausted:
                    empty_reads = 0  # паузы между сеансами — штатное поведение сетевого микрофона
                self.handle_events()
            except Exception:
                # Как и в feed: ошибка распознавания или задачи по горячей клавише (удержание) не
                # должна останавливать голос — иначе он молчит, а оверлей висит на «Распознаю…».
                log.exception("Ошибка в голосовом цикле")
                self._enter_idle()
            if self._mic_borrowed():
                # Команда из текста или по горячей клавише спрашивает «да/нет» голосом:
                # микрофон слушает подтверждение, а цикл ждёт.
                borrowed = True
                self._stopped.wait(0.05)
                continue
            if borrowed:
                borrowed = False
                self._interrupt_phrase()
            block = self._source.read(timeout=0.1)
            if block is None:
                empty_reads += 1
                if self._live and empty_reads >= self._settings.live_empty_reads:
                    # Микрофон отключили. Если он появится снова, ждём явной активации.
                    self._enter_idle()
                if stop_when_exhausted and empty_reads > 3:
                    return
                continue
            empty_reads = 0
            if self._paused:  # звук читается, чтобы не копился в очереди, но не слушается
                continue
            try:
                self.feed(block)
            except Exception:
                log.exception("Ошибка в голосовом цикле")
                self._enter_idle()

    def feed(self, block: np.ndarray) -> None:
        """Обрабатывает один блок звука (32 мс)."""
        self._clock_ms += BLOCK_MS
        speaking = self._speech.speaking and self._clock_ms > self._chime_until_ms
        if self._live and self.state is not VoiceState.HOLDING:
            if not self._stop_requested.is_set():
                self._live_block(block, speaking, working=False)
            return
        if speaking or (self.state is VoiceState.IDLE and self._busy is not None and self._busy()):
            if not self._stop_only:
                self._stop_only = True
                self._interrupt_phrase()  # в речи ассистента и во время задачи ищем только «стоп»
            if self._stop_block(block, over_speech=speaking):
                self._enter_idle()
            return
        if self._stop_only:
            # Ассистент договорил (или задача кончилась): отбрасываем эхо и начинаем фразу
            # с чистого листа. Окно ожидания отсчитывается от конца речи, а не от начала ответа.
            self._stop_only = False
            self._mute_until_ms = self._clock_ms + _ECHO_GUARD_MS
            self._reset_audio_state()
            if self.state is VoiceState.LISTENING:
                self._deadline_ms = self._mute_until_ms + self._listen_window_ms
        if self._clock_ms < self._mute_until_ms:
            return

        if self.state is VoiceState.HOLDING:
            self._hold_buffer.append(block)
            self._dictate(block)
            if len(self._hold_buffer) * BLOCK_MS >= self._settings.max_phrase_seconds * 1000:
                self._process(np.concatenate(self._hold_buffer), "hold")
            return

        event = self._segmenter.feed(block, self._vad(block))
        if self.state is VoiceState.IDLE:
            self._idle_block(block, event)
        elif self.state is VoiceState.LISTENING:
            if event is SegmentEvent.START:
                self._begin_capture()
            elif self._clock_ms >= self._deadline_ms and not self._segmenter.in_speech:
                self._enter_idle()
        elif self.state is VoiceState.CAPTURING:
            if event is SegmentEvent.END:
                self._process(self._segmenter.segment_audio, "listen")
            elif event is SegmentEvent.DISCARD:
                self._forget_dictation()  # это был шум: показанные «слова» убираем
                self._set_state(VoiceState.LISTENING)
            else:
                self._dictate(block)

    # --- Состояния ------------------------------------------------------------------

    def _begin_capture(self) -> None:
        self._set_state(VoiceState.CAPTURING)
        # Начало фразы (с запасом до неё) уже в сегментаторе — слова считаются и по нему.
        audio = self._segmenter.current_audio()
        for start in range(0, len(audio) - BLOCK_SIZE + 1, BLOCK_SIZE):
            self._dictate(audio[start : start + BLOCK_SIZE])

    def _start_live(self) -> None:
        if not self._live and self._on_live_start is not None:
            self._on_live_start()
        self._source.flush()
        self._stop_only = False
        self._segmenter = self._live_segmenter
        self._live = True
        self._report("live", "on")
        self._listen(chime=True)

    def _live_block(self, block: np.ndarray, speaking: bool, *, working: bool) -> bool:
        """Один и тот же буфер во время запроса, воспроизведения и ожидания.

        True — прервали задачу. Пока её поток выходит, продолжение сохраняет очередь микрофона.
        Смену состояния и показ первых слов откладываем до результата прерванной задачи.
        """
        playing = getattr(self._speech, "playback", None)
        block = self._echo.filter(block, playing)
        # Silero помнит несколько предыдущих блоков. Обновляем его состояние,
        # но отфильтрованное эхо не засчитываем как речь для перебивания.
        probability = self._vad(block)
        event = self._segmenter.feed(block, 0.0 if self._echo.suppressed else probability)
        if event is SegmentEvent.START:
            self._playback_texts = self._echo.texts
            if not self._playback_texts and (text := getattr(self._speech, "playing_text", "")):
                self._playback_texts = (text,)
        if self.state is VoiceState.CAPTURING and self._segmenter.in_speech:
            # Whisper может работать, пока Vosk проверяет «стоп» и обновляет слова на экране.
            self._recognize_ahead()
        if self._stop_spotter is not None:
            heard = self._spot(self._stop_spotter, block, event)
            if heard is not None and self.is_stop(heard):
                self._stop_heard(heard.text)
                self._enter_idle()
                return True
        if speaking:
            self._deadline_ms = self._clock_ms + self._listen_window_ms
        if self._segmenter.in_speech:
            if self.state is VoiceState.CAPTURING:
                self._dictate(block)
            elif self._segmenter.speech_ms >= self._segmenter.settings.min_speech_ms:
                # Один шумовой всплеск не прерывает ответ. Сохраняем и первые ~200 мс речи.
                task = self._session.current if self._session else None
                if task and task.begin_speech():
                    # Не теряем очередь шагов, пока Whisper отличает «пауза» от уточнения.
                    self._steering = task
                elif working and self._on_barge is not None:
                    self._on_barge()
                if working or speaking:
                    self._speech.stop()
                if working and not self._steering:
                    return True
                self._begin_capture()
        elif self._steering and event in (SegmentEvent.END, SegmentEvent.DISCARD):
            return self._finish_steering(working, event)
        elif not working:
            if event is SegmentEvent.END:
                self._process(self._segmenter.segment_audio, "listen")
            elif self._clock_ms >= self._deadline_ms:
                self._enter_idle()
        return False

    def _finish_steering(self, working: bool, event: SegmentEvent) -> bool:
        """Та же запись и те же параметры Whisper, что у обычной фразы Live."""
        task, self._steering = self._steering, None
        assert task is not None
        try:
            if event == SegmentEvent.END and task.active:
                self._set_state(VoiceState.PROCESSING)
                self._report("recognizing")
                text = self._transcribe(self._segmenter.segment_audio, "listen").text
                if self._stop_requested.is_set() or not task.active:
                    return True
                normalized = self._normalizer.normalize(text)
                if normalized and not self._is_echo(text):
                    if is_stop_phrase(normalized) or normalized in _LIVE_END:
                        self._stop_heard(text)
                        self._enter_idle()
                        return True
                    self._report("recognized", text)
                    task.end_speech(text, normalized=normalized)
            return False
        except Exception:
            task.control("stop")
            raise
        finally:
            task.end_speech("")
            self._reset_audio_state()
            if self._live and not self._stop_requested.is_set():
                self._deadline_ms = self._clock_ms + self._listen_window_ms
                self._set_state(VoiceState.PROCESSING if working else VoiceState.LISTENING)

    def _idle_block(self, block: np.ndarray, event: SegmentEvent) -> None:
        """Ожидание имени: Vosk получает только звук, в котором есть речь.

        Решение принимается в конце фразы по окончательному результату Vosk
        с уверенностью не ниже wake_confidence.
        """
        if self._spotter is None or not self._settings.wake_word:
            return
        heard = self._spot(self._spotter, block, event)
        if heard is None:
            return
        log.debug("Vosk: %s", heard.describe())
        if event is SegmentEvent.END and heard.find([self._wake_phrase], self._settings.wake_confidence):
            log.info("Услышано имя ассистента: %s", heard.describe())
            if self.is_stop(heard):  # «Джарвис, стоп»: «стоп» есть в грамматике имени, Whisper не нужен
                self._stop_heard(heard.text)
                self._enter_idle()
                return
            self._on_wake(heard)

    def _spot(self, spotter: Spotter, block: np.ndarray, event: SegmentEvent) -> SpotResult | None:
        """Подаёт речь распознавателю; в конце фразы возвращает всё услышанное в ней, иначе None.

        Vosk получает только звук, в котором есть речь (с запасом до её начала).
        """
        if event is SegmentEvent.START:
            self._heard = SpotResult()
            audio = self._segmenter.current_audio()
            for start in range(0, len(audio) - BLOCK_SIZE + 1, BLOCK_SIZE):
                self._collect(spotter.accept(audio[start : start + BLOCK_SIZE]))
        elif self._segmenter.in_speech:
            self._collect(spotter.accept(block))
        elif event in (SegmentEvent.END, SegmentEvent.DISCARD):
            heard = self._heard + spotter.finish()
            self._heard = SpotResult()
            return heard
        return None

    def _collect(self, result: SpotResult | None) -> None:
        if result is not None:
            self._heard = self._heard + result

    def _stop_block(self, block: np.ndarray, over_speech: bool = False) -> bool:
        """Ищет «стоп» / «отмена» во время задачи или речи ассистента. True — услышано.

        over_speech — ассистент говорит: его голос из колонок попадает в микрофон, и фраза
        пользователя тонет в нём. Тогда «Джарвис, стоп» засчитывается и посреди фразы — уже
        по куску, который Vosk распознал до паузы.
        """
        if self._stop_spotter is None:
            return False
        event = self._segmenter.feed(block, self._vad(block))
        heard = self._spot(self._stop_spotter, block, event)
        if heard is None:
            if not (over_speech and self._heard.words and self._named_stop(self._heard)):
                return False
            heard = self._heard
        else:
            log.debug("Vosk (стоп): %s", heard.describe())
            if not self.is_stop(heard, over_speech):
                return False
        self._stop_heard(heard.text)
        return True

    def _stop_heard(self, text: str) -> None:
        """Услышан «стоп». Сначала прерывается задача, потом речь: так прерванная задача
        не успеет поставить в очередь новую фразу."""
        log.info("Услышано «%s» — останавливаю", text)
        if self._on_stop is not None:
            self._on_stop()
        self._speech.stop()
        self._report("stopped", text)

    def is_stop(self, heard: SpotResult, over_speech: bool = False) -> bool:
        """Во фразе только стоп-слова (и, может быть, имя), а стоп-слово распознано уверенно.

        Поэтому «стоп» посреди разговора или ответа ассистента ничего не прерывает.
        Короткое «стоп» детектор речи иногда считает шумом — такая фраза тоже проверяется.
        over_speech — ассистент говорит: «Джарвис, стоп» засчитывается и среди других слов.
        """
        words = {word for word, _ in heard.words}
        if (
            words
            and words <= self._stop_words
            and heard.find(STOP_PHRASES, self._settings.stop_confidence) is not None
        ):
            return True
        return over_speech and self._named_stop(heard)

    def _named_stop(self, heard: SpotResult) -> bool:
        """Имя и сразу стоп-слово, оба уверенно: «Джарвис, стоп» среди речи ассистента."""
        return heard.find(self._named_stops, self._settings.stop_confidence) is not None

    def _on_wake(self, heard: SpotResult) -> None:
        """Имя распознано в только что закончившейся фразе.

        Если сказали только «Джарвис», Whisper не нужен: сразу сигнал и ожидание команды.
        Одних слов Vosk для этого мало: с маленькой грамматикой он может вернуть
        «джарвис» и на «Джарвис, открой ютуб», не отметив остальное как [unk].
        Поэтому «только имя» — это ещё и короткая речь; всё длиннее распознаёт Whisper.
        """
        only_name = heard.known_words == self._wake_phrase.split() and not heard.has_unknown
        span_ms = self._segmenter.speech_span_ms
        if only_name and span_ms <= self._name_only_ms:
            self._listen(chime=True)
            return
        log.debug("Речь с именем %d мс — распознаю с имени", span_ms)
        audio = self._segmenter.segment_audio
        start = heard.start_of(self._wake_phrase, self._settings.wake_confidence)
        cut = int(((start or 0.0) - _NAME_LEAD_S) * SAMPLE_RATE)
        if cut >= BLOCK_SIZE:  # до имени говорили — это не команда, Whisper этого не услышит
            log.info("До имени %.1f с речи — распознаю только с имени", start)
            audio = audio[cut:]
        self._process(audio, "wake")

    def mentions_name(self, text: str) -> bool:
        """Есть ли имя ассистента в тексте (с учётом вариантов написания: «Jarvis», «Джервис»)."""
        return self._name_in(text) is not None

    def after_name(self, text: str) -> str | None:
        """Что сказано после обращения по имени, с заглавной буквы; None — имени в тексте нет.

        «Слушай, Джарвис, открой ютуб.» → «Открой ютуб.»; «Открой ютуб, Джарвис.» → «»;
        «Джарвис! Джарвис, открой ютуб.» → «Открой ютуб.»
        """
        name = self._name_in(text)
        if name is None:
            return None
        rest = text[name.end() :].lstrip(_LEADING_PUNCT)
        while (again := _WORD_RE.match(rest)) is not None and self._sounds_like_name(again.group()):
            rest = rest[again.end() :].lstrip(_LEADING_PUNCT)  # позвали ещё раз — это тоже не команда
        return rest[:1].upper() + rest[1:]

    def _name_in(self, text: str) -> re.Match[str] | None:
        """Обращение по имени: первое слово, равное имени или варианту его написания, а если
        такого нет — первое похожее («Джервис»).

        Поэтому в «Попрошу Джарвиса. Джарвис, открой ютуб» обращение — второе: «Джарвиса» —
        упоминание имени, а не обращение.
        """
        words = list(_WORD_RE.finditer(text))
        exact = next((word for word in words if basic_clean(word.group()) in self._wake_names), None)
        return exact or next((word for word in words if self._sounds_like_name(word.group())), None)

    def _sounds_like_name(self, word: str) -> bool:
        """Узнаётся ли в слове имя ассистента: «Jarvis», «Джервис», «Джарвису»."""
        from rapidfuzz import fuzz

        word_skeleton = skeleton(basic_clean(word))
        if not word_skeleton:
            return False
        return any(fuzz.ratio(word_skeleton, name) >= 80 for name in self._wake_skeletons)

    def _enter_idle(self) -> None:
        if self._live:
            self._live = False
            self._live_segmenter.reset()
            self._segmenter = self._normal_segmenter
            self._echo = EchoGuard()
            self._playback_texts = ()
            self._report("live", "off")
        self._hold_buffer = []
        self._reset_audio_state()
        self._set_state(VoiceState.IDLE)

    def _listen(self, chime: bool, seconds: float | None = None) -> None:
        """Переход к ожиданию фразы без имени.

        Если ассистент сейчас говорит (ответ или сигнал), окно отсчитывается от конца речи.
        """
        if self._live:
            seconds = self._settings.live_timeout
        self._listen_window_ms = int(
            (seconds if seconds is not None else self._settings.listen_timeout) * 1000
        )
        self._reset_audio_state()
        if chime and self._chime is not None:
            audio, rate = self._chime
            self._speech.play_sound(audio, rate)
            # Пока звучит сигнал, микрофон не выключаем: на короткий тон детектор речи
            # не реагирует, а начало команды, сказанной сразу после имени, иначе пропадает.
            self._chime_until_ms = self._clock_ms + len(audio) * 1000 // rate + _CHIME_MARGIN_MS
        self._deadline_ms = self._clock_ms + self._listen_window_ms
        self._set_state(VoiceState.LISTENING)

    def _set_state(self, state: VoiceState) -> None:
        """Меняет состояние и сообщает о нём (только о смене, без повторов)."""
        if state is self.state:
            return
        log.debug("Голос: %s", state)
        self.state = state
        self._report(state.value)

    def _report(self, kind: str, detail: str = "") -> None:
        if self._status is not None:
            self._status.voice_status(kind, detail)

    def _reset_audio_state(self) -> None:
        if self._steering is not None:
            self._steering.end_speech("")
            self._steering = None
        self._drop_draft()
        self._vad.reset()
        self._segmenter.reset()
        self._heard = SpotResult()
        for spotter in (self._spotter, self._stop_spotter):
            if spotter is not None:
                spotter.reset()
        # Фраза оборвалась (ассистент заговорил, микрофон занят подтверждением): слова — с экрана.
        self._forget_dictation()

    def _interrupt_phrase(self) -> None:
        """Звук оборвался посреди фразы (ассистент заговорил, микрофон занят подтверждением): фраза
        ждётся заново. Иначе цикл остался бы в CAPTURING без её конца и без срока ожидания — а с ним
        и оверлей «Слушаю…» на экране.
        """
        self._reset_audio_state()
        if self.state is VoiceState.CAPTURING:
            self._deadline_ms = self._clock_ms + self._listen_window_ms
            self._set_state(VoiceState.LISTENING)

    def _dictate(self, block: np.ndarray) -> None:
        """Слова текущей фразы по ходу речи — в оверлей (partial), когда они изменились."""
        if self._dictation is None:
            return
        try:
            text = self._dictation.accept(block)
        except Exception:
            log.debug("Слова по ходу речи не распознались", exc_info=True)
            return
        if text is not None and text != self._dictated:
            self._dictated = text
            self._report("partial", text)

    def _forget_dictation(self) -> None:
        if self._dictation is not None:
            self._dictation.reset()
        if self._dictated:
            self._dictated = ""
            self._report("partial", "")

    def handle_events(self) -> None:
        """Обрабатывает накопившиеся события горячих клавиш (вызывается в потоке цикла)."""
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return
            if event in ("pause", "resume"):
                self._pause(event == "pause")
            elif event == "stop":
                self._stop_requested.clear()
                if self.state is not VoiceState.PROCESSING:
                    self._enter_idle()
            elif self._paused:
                continue  # на паузе горячие клавиши не активируют прослушивание
            elif event == "live_timeout" and self._live:
                new_ms = int(self._settings.live_timeout * 1000)
                self._deadline_ms += new_ms - self._listen_window_ms
                self._listen_window_ms = new_ms
            elif event == "live" and self.state in (VoiceState.IDLE, VoiceState.LISTENING):
                if not self._live and not self._speech.speaking and not (self._busy and self._busy()):
                    self._start_live()
            elif event == "ptt" and self.state in (VoiceState.IDLE, VoiceState.LISTENING):
                self._speech.stop()
                self._source.flush()
                self._listen(chime=True)
            elif event == "hold_start" and self.state is not VoiceState.PROCESSING:
                self._drop_draft()
                self._source.flush()
                self._hold_buffer = []
                if self._dictation is not None:
                    self._dictation.reset()
                self._dictated = ""
                self._set_state(VoiceState.HOLDING)
            elif event == "hold_end" and self.state is VoiceState.HOLDING:
                audio = np.concatenate(self._hold_buffer) if self._hold_buffer else np.zeros(0, np.int16)
                self._process(audio, "hold")

    def _pause(self, paused: bool) -> None:
        if paused == self._paused:
            return
        self._paused = paused
        self._stop_requested.clear()
        log.info("Прослушивание %s", "на паузе" if paused else "продолжено")
        self._enter_idle()
        if paused:
            self._report("paused")
        else:
            self._source.flush()
            self._report(VoiceState.IDLE.value)

    # --- Обработка фразы ------------------------------------------------------------

    def _recognize_ahead(self) -> None:
        """В Live до конца паузы можно распознать звук, но ещё нельзя действовать."""
        if not self._segmenter.tail_ready:
            self._drop_draft()  # речь продолжилась, прежняя запись уже неполна
            return
        if self._draft is not None or self._stop_requested.is_set():
            return
        start = getattr(self._stt, "transcribe_ahead", None)
        if start is None:
            return
        # Занятый Whisper не ставит работу в очередь. Следующий блок этой же паузы
        # даст ещё одну попытку с тем же концом записи.
        audio = self._segmenter.recognition_audio()
        future = start(audio, beam_size=self._settings.live_beam_size)
        if future is not None:
            self._draft = (audio, future)

    def _drop_draft(self) -> None:
        if self._draft is not None:
            self._draft[1].cancel()
            self._draft = None

    def _transcribe(self, audio: np.ndarray, origin: str) -> Transcript:
        if not self._live:
            return self._stt.transcribe(audio)
        draft, self._draft = self._draft, None
        if draft is not None:
            samples, future = draft
            # Даже тихое продолжение между словами меняет итоговую запись. Черновик
            # для другой записи не должен попасть ни в команды, ни в историю, ни в модель.
            if origin == "listen" and np.array_equal(samples, audio):
                while not future.done():
                    if self._stop_requested.is_set() or self._stopped.is_set():
                        future.cancel()
                        return Transcript("", 0)
                    wait([future], timeout=0.05)
                try:
                    return future.result()
                except Exception:
                    log.debug("Не удалось распознать в паузе, повторяю по полной записи", exc_info=True)
            else:
                future.cancel()
        if self._stop_requested.is_set() or self._stopped.is_set():
            return Transcript("", 0)
        return self._stt.transcribe(audio, beam_size=self._settings.live_beam_size)

    def _process(self, audio: np.ndarray, origin: str) -> None:
        """Распознаёт фразу, выполняет её и решает, что слушать дальше.

        Задержка считается от конца речи: фраза закончена, когда VAD услышал паузу
        (voice.min_silence_ms), поэтому пауза входит в задержку. В режиме удержания
        клавиш конец фразы — отпускание клавиш, паузы нет.
        """
        self._set_state(VoiceState.PROCESSING)
        self._report("recognizing")
        self._hold_buffer = []
        self._dictated = ""  # показанные слова дальше сменит текст Whisper — стирать их не нужно
        if len(audio) < BLOCK_SIZE * 4:  # меньше ~130 мс — не фраза
            self._enter_idle()
            return
        pause_ms = 0 if origin == "hold" else self._segmenter.pause_ms
        # Часть работы Whisper могла пройти во время паузы. Учитываем её только один раз.
        started = time.perf_counter()
        transcript = self._transcribe(audio, origin)
        wait_ms = (time.perf_counter() - started) * 1000
        log.info(
            "Конец речи → текст: %.0f мс (пауза %d мс + ожидание текста %.0f мс, Whisper %.0f мс, "
            "звук %.1f с): «%s»",
            pause_ms + wait_ms, pause_ms, wait_ms, transcript.duration_ms,
            len(audio) / SAMPLE_RATE, transcript.text,
        )  # fmt: skip
        if self._stop_requested.is_set():
            # Пока фраза распознавалась, нажали «Стоп» или Ctrl+Alt+Q — её не выполняем.
            self._stop_requested.clear()
            log.info("Остановлено во время распознавания — «%s» не выполняю", transcript.text)
            self._enter_idle()
            return
        text = transcript.text
        if not text or (self._live and self._is_echo(text)):
            if self._live:
                # Шум и эхо не продлевают разговор.
                self._reset_audio_state()
                self._set_state(VoiceState.LISTENING)
            else:
                self._enter_idle()
            return
        if origin == "wake":
            if self._settings.verify_wake_word and not self.mentions_name(text):
                # Vosk «услышал» имя, а Whisper его не слышит — скорее всего, ложное срабатывание.
                log.info("Имени нет в распознанном «%s» — игнорирую", text)
                self._enter_idle()
                return
            command = self.after_name(text)
            if command is not None and command != text:
                # Сказанное до имени обращено не к ассистенту: команда — только то, что после него.
                log.info("Команда после имени: «%s»", command)
                text = command
        normalized = self._normalizer.normalize(text)
        if not normalized:
            # Во фразе было только имя (или всё сказано до него) — ждём саму команду.
            self._listen(chime=True)
            return
        if self._settings.allow_live_by_voice and normalized in _LIVE_START:
            self._start_live()
            return
        if is_stop_phrase(normalized) or (self._live and normalized in _LIVE_END):
            # «Стоп» вместо команды: остановить ассистента, а не искать команду.
            self._stop_heard(text)
            self._enter_idle()
            return
        self._report("recognized", text)
        started = time.perf_counter()
        result, stopped = self._run_task(text)
        action_ms = (time.perf_counter() - started) * 1000
        total_ms = pause_ms + wait_ms + action_ms
        log.info("Текст → результат: %.0f мс; конец речи → результат: %.0f мс", action_ms, total_ms)
        self._report(
            "latency",
            f"{total_ms:.0f} мс от конца речи: пауза {pause_ms} + ожидание текста "
            f"{wait_ms:.0f} + выполнение {action_ms:.0f}",
        )
        if self._status is not None and result is not None:
            self._status.voice_result(result)
        self._after_response(followup=not stopped and getattr(result, "handled", True))

    def _is_echo(self, text: str) -> bool:
        """Второй барьер на случай, когда микрофон сильно исказил воспроизводимую речь."""
        if not self._playback_texts:
            return False
        clean = basic_clean(text)
        if not clean or is_stop_phrase(clean):
            return False
        spoken = [basic_clean(sentence) for sentence in self._playback_texts]
        return clean in spoken or (" " in clean and f" {clean} " in f" {' '.join(spoken)} ")

    def _run_task(self, text: str) -> tuple[Any, bool]:
        """Выполняет фразу; если задан stop_spotter, тем временем слушает «стоп».

        Returns:
            Результат конвейера и то, прервал ли пользователь задачу голосом.
        """
        if self._stop_requested.is_set():
            return None, True
        if self._stop_spotter is None and not self._live:
            return self._handle_text(text, self._confirmer), False
        outcome: list[Any] = []
        failure: list[BaseException] = []

        def work() -> None:
            try:
                if not self._stop_requested.is_set():
                    outcome.append(self._handle_text(text, self._confirmer))
            except BaseException as exc:  # ошибку разбирает голосовой цикл, как без отдельного потока
                failure.append(exc)

        worker = threading.Thread(target=work, name="voice-task", daemon=True)
        worker.start()
        stopped = self._watch_task(worker)
        if failure:
            raise failure[0]
        return (outcome[0] if outcome else None), stopped

    def _watch_task(self, worker: threading.Thread) -> bool:
        """Ждёт конца задачи и слушает «стоп» / «отмена». True — задачу прервали голосом.

        Пока голосовое подтверждение спрашивает «да/нет», микрофон слушает оно.
        """
        stopped = False
        self._reset_audio_state()
        while worker.is_alive() and not self._stopped.is_set():
            if stopped or self._stop_requested.is_set():
                worker.join(timeout=0.1)  # задача прервана — ждём, пока она это заметит
            elif self._mic_borrowed():
                self._reset_audio_state()  # после подтверждения — с чистого листа
                worker.join(timeout=0.05)
            elif (block := self._source.read(timeout=0.1)) is not None:
                self._clock_ms += BLOCK_MS
                # Нейросеть говорит ответ по предложениям, пока задача ещё идёт.
                if self._live:
                    stopped = self._live_block(block, self._speech.speaking, working=True)
                else:
                    stopped = self._stop_block(block, over_speech=self._speech.speaking)
            else:
                worker.join(timeout=0.01)
        if self._steering:
            # Если задача успела закончиться, незаконченная фраза станет обычной репликой.
            self._steering.end_speech("")
            self._steering = None
        return stopped

    def _mic_borrowed(self) -> bool:
        """Голосовое подтверждение сейчас само слушает микрофон."""
        return bool(getattr(self._confirmer, "listening", False))

    def _after_response(self, followup: bool) -> None:
        """После ответа: дождаться конца речи, затем слушать продолжение без имени.

        Если фраза не обработана («Не знаю такой команды»), продолжения не ждём:
        иначе разговор рядом или эхо ответа получали бы ответ за ответом.
        """
        if self._live and not self._stop_requested.is_set() and not self._stopped.is_set():
            if self._segmenter.speech_ms >= self._segmenter.settings.min_speech_ms:
                self._speech.stop()  # запоздалый результат прерванной команды
                self._begin_capture()
            else:
                # Новая реплика могла начаться в конце запроса. Даже если VAD ещё молчит,
                # сохраняем запас звука перед началом речи, чтобы не потерять первый слог.
                self._deadline_ms = self._clock_ms + self._listen_window_ms
                self._set_state(VoiceState.LISTENING)
            return
        self._source.flush()
        if followup and not self._stop_requested.is_set() and self._settings.followup_seconds > 0:
            self._listen(chime=False, seconds=self._settings.followup_seconds)
        else:
            self._enter_idle()
