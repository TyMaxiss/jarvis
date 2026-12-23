"""Тесты голосового цикла на поддельных компонентах."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from assistant.audio.capture import SAMPLE_RATE
from assistant.audio.vad import SegmenterSettings, SileroVAD, SpeechSegmenter
from assistant.audio.wakeword import SpotResult
from assistant.nlu.normalize import Normalizer
from assistant.voice import VoiceLoop, VoiceSettings, VoiceState, name_only_limit_ms
from tests.conftest import wait_until
from tests.voice_fakes import (
    STOP,
    WAKE,
    FakeDictation,
    FakeSource,
    FakeSpeech,
    FakeSpotter,
    FakeSTT,
    FakeVAD,
    RecordingStatus,
    WordsSpotter,
    blocks,
    silence,
    speech,
)

SCRIPT = {
    5001: "Джарвис, открой ютуб.",
    5002: "Сделай громче.",
    5003: "Который час?",
    5004: "Сделай тише.",  # без имени: Vosk «ослышался», Whisper имени не слышит
    5005: "Джарвис.",
    5006: "Стоп.",
    5007: "Хватит!",
    5008: "Джарвис, отмена.",
    WAKE: "Джарвис.",
    6666: "Джарвис, субтитры сделал DimaTorzok",
    5009: "Слушай, Маша, пойдём гулять. Джарвис, открой ютуб.",  # имя посреди разговора
    5010: "Открой ютуб, Джарвис.",  # имя после команды
}
ECHO = 4444  # голос ассистента из колонок в микрофоне


@dataclass(frozen=True)
class Unhandled:
    """Результат конвейера для фразы, которую он не понял («Не знаю такой команды»)."""

    text: str
    handled: bool = False


class Harness:
    """Собирает цикл и запоминает, какие фразы дошли до конвейера.

    understood=False — конвейер отвечает «не понял» на любую фразу.
    stop=True — цикл слушает «стоп» (блоки STOP); stopped — услышан ли он.
    task — что ещё делает конвейер с фразой (например, ждёт, пока его прервут).
    """

    def __init__(
        self,
        audio: np.ndarray,
        spotter: FakeSpotter | None = None,
        speech_out: FakeSpeech | None = None,
        settings: VoiceSettings | None = None,
        reply: str | None = "Готово",
        understood: bool = True,
        stop: bool = False,
        confirmer: object | None = None,
        stop_spotter: object | None = None,
        busy: Callable[[], bool] | None = None,
        dictation: FakeDictation | None = None,
    ) -> None:
        self.handled: list[str] = []
        self.source = FakeSource(audio)
        self.speech = speech_out or FakeSpeech()
        self.status = RecordingStatus()
        self.stt = FakeSTT(SCRIPT)
        self.stopped = threading.Event()
        self.barged = threading.Event()
        self.task: Callable[[str], object] | None = None
        self._reply = reply

        def handle(text: str, confirmer: object) -> object:
            self.handled.append(text)
            if self._reply:
                self.speech.say(self._reply)
            if self.task is not None:
                self.task(text)
            return text if understood else Unhandled(text)

        self.loop = VoiceLoop(
            source=self.source,
            vad=FakeVAD(),
            segmenter=SpeechSegmenter(SegmenterSettings(min_silence_ms=500)),
            spotter=spotter if spotter is not None else FakeSpotter(),
            stt=self.stt,
            handle_text=handle,
            speech=self.speech,
            normalizer=Normalizer(["джарвис"]),
            settings=settings or VoiceSettings(followup_seconds=3, listen_timeout=3),
            wake_names=["джарвис", "jarvis"],
            status=self.status,
            confirmer=confirmer,  # type: ignore[arg-type]
            chime=(np.zeros(2205, dtype=np.float32), 22050),
            stop_spotter=stop_spotter or (FakeSpotter(word="стоп", value=STOP) if stop else None),  # type: ignore[arg-type]
            on_stop=self.stopped.set,
            on_barge=self.barged.set,
            busy=busy,
            dictation=dictation,
        )

    def run(self) -> Harness:
        self.loop.run(stop_when_exhausted=True)
        return self


def test_wake_word_inside_phrase() -> None:
    audio = np.concatenate([silence(500), speech(WAKE, 300), speech(5001, 700), silence(1200)])
    h = Harness(audio).run()
    assert h.handled == ["Открой ютуб."]
    assert ("recognized", "Открой ютуб.") in h.status.events


def test_only_words_after_name_are_the_command() -> None:
    # «Слушай, Маша, пойдём гулять. Джарвис, открой ютуб» одним духом: сказанное до имени
    # обращено не к ассистенту — ни Whisper (звук до имени), ни конвейер (текст) его не получают.
    audio = np.concatenate(
        [silence(300), speech(5009, 1500), speech(WAKE, 300), speech(5009, 700), silence(1200)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Открой ютуб."]
    assert ("recognized", "Открой ютуб.") in h.status.events
    # Whisper получил звук с 0,4 с до имени: 400 мс разговора, имя и команду, а не все 2,5 с.
    assert h.stt.speech_ms == [pytest.approx(1400, abs=32)]
    whole = Harness(np.concatenate([silence(500), speech(WAKE, 300), speech(5001, 700), silence(1200)])).run()
    assert whole.stt.speech_ms == [1000]  # с имени и начинали — обрезать нечего


def test_command_said_before_name_is_not_executed() -> None:
    # «Открой ютуб, Джарвис»: после имени ничего — сигнал, и ассистент ждёт команду.
    audio = np.concatenate(
        [silence(300), speech(5010, 900), speech(WAKE, 300), silence(1000), speech(5002, 800), silence(1200)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Сделай громче."]
    assert h.speech.sounds == 1


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("Слушай, Джарвис, открой ютуб.", "Открой ютуб."),
        ("Джарвис, открой ютуб.", "Открой ютуб."),
        ("Джарвис.", ""),
        ("Открой ютуб, Джарвис!", ""),
        ("Jarvis, open YouTube", "Open YouTube"),
        ("Эй, Джервис — который час?", "Который час?"),
        ("Джарвис, скажи «Джарвис».", "Скажи «Джарвис»."),
        # «Джарвису», «Джарвиса» рядом с самим именем — упоминание, обращение — имя.
        ("Скажи Джарвису привет. Джарвис, открой ютуб.", "Открой ютуб."),
        ("Сейчас попрошу Джарвиса. Джарвис, открой ютуб.", "Открой ютуб."),
        ("Джарвис, найди, кто озвучивал Джарвиса.", "Найди, кто озвучивал Джарвиса."),
        ("Джарвиса, открой ютуб.", "Открой ютуб."),  # Whisper ослышался — всё равно обращение
        ("Джарвис! Джарвис, открой ютуб.", "Открой ютуб."),
        ("Сделай тише", None),
    ],
)
def test_after_name(text: str, command: str | None) -> None:
    assert Harness(silence(100)).loop.after_name(text) == command


def test_only_name_then_command() -> None:
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(1000), speech(5002, 800), silence(1200)])
    h = Harness(audio).run()
    assert h.handled == ["Сделай громче."]
    assert h.speech.sounds == 1  # сигнал «слушаю» после имени
    assert h.stt.calls == [5002]  # для одного имени Whisper не нужен


def test_words_are_shown_while_the_command_is_said() -> None:
    # После имени: пока говорят команду, оверлей получает слова (partial), потом — текст Whisper.
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(1000), speech(5002, 800), silence(1200)])
    h = Harness(audio, dictation=FakeDictation()).run()
    events = h.status.events
    partials = [detail for state, detail in events if state == "partial"]
    assert partials == ["сделай", "сделай громче"]
    first = events.index(("partial", "сделай"))
    assert events.index(("capturing", "")) < first < events.index(("recognizing", ""))
    assert events.index(("recognizing", "")) < events.index(("recognized", "Сделай громче."))
    assert h.handled == ["Сделай громче."]


def test_name_with_command_in_one_breath_has_no_live_words() -> None:
    # «Джарвис, открой ютуб» одной фразой: пока она не кончилась, неизвестно, к нам ли она.
    audio = np.concatenate([silence(500), speech(WAKE, 300), speech(5001, 700), silence(1200)])
    h = Harness(audio, dictation=FakeDictation()).run()
    assert not [event for event in h.status.events if event[0] == "partial"]
    assert h.handled == ["Открой ютуб."]


def test_noise_clears_live_words() -> None:
    # Короткий шум после имени детектор речи отбрасывает: показанные «слова» убираются.
    settings = VoiceSettings(followup_seconds=3, listen_timeout=3)
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(1000), speech(5002, 200), silence(1500)])
    h = Harness(audio, settings=settings, dictation=FakeDictation(words_every=2)).run()
    partials = [detail for state, detail in h.status.events if state == "partial"]
    assert partials and partials[-1] == "" and not h.handled


def test_live_words_are_cleared_when_assistant_starts_speaking() -> None:
    # Посреди фразы ассистент заговорил (напоминание): фраза оборвалась — её слова убираются с экрана.
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(1000), speech(5002, 800), silence(1500)])
    h = Harness(audio, dictation=FakeDictation(words_every=3))
    read = h.source.read

    def read_and_speak(timeout: float) -> np.ndarray | None:
        block = read(timeout)
        if h.source.reads == 68:  # слова уже показаны, фраза ещё говорится
            h.speech.remaining = 20
        return block

    h.source.read = read_and_speak  # type: ignore[method-assign]
    h.run()
    partials = [detail for state, detail in h.status.events if state == "partial"]
    assert partials[:2] == ["сделай", "сделай громче"] and partials[-1] == ""


def test_phrase_cut_by_assistant_speech_does_not_leave_loop_capturing() -> None:
    # Посреди фразы заговорил ассистент (напоминание, сигнал на медленном устройстве), а после — тишина:
    # цикл снова ждёт фразу и по сроку уходит в покой, а не «слушает» бесконечно (оверлей висел бы).
    settings = VoiceSettings(followup_seconds=2, listen_timeout=2)
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(1000), speech(5002, 800), silence(4000)])
    h = Harness(audio, settings=settings)
    read = h.source.read

    def read_and_speak(timeout: float) -> np.ndarray | None:
        block = read(timeout)
        if h.source.reads == 68:  # фраза ещё говорится
            h.speech.remaining = 40
        return block

    h.source.read = read_and_speak  # type: ignore[method-assign]
    h.run()
    states = [state for state, _ in h.status.events if state in ("listening", "capturing", "idle")]
    assert states[-1] == "idle", states
    assert h.loop.state is VoiceState.IDLE and not h.handled


def test_error_in_hold_mode_does_not_stop_voice() -> None:
    # Удержание клавиш: фраза распознаётся в handle_events. Ошибка там (CUDA, задача) не должна убивать
    # поток голоса — иначе он молчит, а оверлей висит на «Распознаю…».
    settings = VoiceSettings(push_to_talk_mode="hold")
    h = Harness(np.concatenate([silence(300), speech(5002, 600), silence(1500)]), settings=settings)

    def broken(audio: np.ndarray) -> object:
        raise RuntimeError("CUDA failed with error out of memory")

    h.stt.transcribe = broken  # type: ignore[method-assign]
    read = h.source.read

    def read_and_hold(timeout: float) -> np.ndarray | None:
        if h.source.reads == 2:
            h.loop.hold_start()
        elif h.source.reads == 40:
            h.loop.hold_end()
        return read(timeout)

    h.source.read = read_and_hold  # type: ignore[method-assign]
    h.run()  # без защиты исключение вылетело бы из run()
    states = [state for state, _ in h.status.events]
    assert "holding" in states and "recognizing" in states and states[-1] == "idle", states
    assert h.loop.state is VoiceState.IDLE


def test_command_said_during_chime_is_not_cut() -> None:
    # Пауза после имени чуть дольше min_silence_ms (500 мс в Harness): имя — отдельная фраза,
    # звучит сигнал, а команду начинают сразу, не дожидаясь его конца.
    audio = np.concatenate([silence(300), speech(WAKE, 500), silence(550), speech(5002, 800), silence(1200)])
    h = Harness(audio).run()
    assert h.handled == ["Сделай громче."]
    assert h.speech.sounds == 1
    assert h.stt.speech_ms[-1] >= 790  # команда целиком, без потерянного начала


def test_name_and_command_when_vosk_hears_only_name() -> None:
    # Vosk вернул только «джарвис» без [unk], но речь длинная — значит, была и команда.
    audio = np.concatenate([silence(300), speech(WAKE, 400), speech(5001, 900), silence(1200)])
    h = Harness(audio, spotter=FakeSpotter(unk=False)).run()
    assert h.handled == ["Открой ютуб."]
    assert h.speech.sounds == 0  # без сигнала «слушаю»: команда уже прозвучала


def test_long_name_only_goes_through_whisper() -> None:
    # Протяжное «Джаааарвис» дольше предела: его распознаёт Whisper, и ассистент ждёт команду.
    audio = np.concatenate(
        [silence(300), speech(WAKE, 1100), silence(1000), speech(5002, 800), silence(1200)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Сделай громче."]
    assert h.stt.calls == [WAKE, 5002]
    assert h.speech.sounds == 1


@pytest.mark.parametrize(("name", "limit"), [("джарвис", 800), ("jarvis", 800), ("эй компьютер", 1300)])
def test_name_only_limit(name: str, limit: int) -> None:
    assert name_only_limit_ms(name) == limit


def test_only_name_recognized_by_whisper_then_command() -> None:
    # Vosk услышал имя и ещё что-то, а Whisper — только «Джарвис.»: ждём команду.
    audio = np.concatenate(
        [silence(300), speech(WAKE, 300), speech(5005, 400), silence(1000), speech(5003, 800), silence(1200)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Который час?"]
    assert h.stt.calls == [5005, 5003]


def test_low_confidence_name_is_ignored() -> None:
    audio = np.concatenate([silence(300), speech(WAKE, 300), speech(5001, 700), silence(1200)])
    h = Harness(audio, spotter=FakeSpotter(conf=0.5)).run()
    assert h.handled == [] and h.stt.calls == []


def test_false_wake_rejected_by_whisper() -> None:
    # Vosk уверен, что слышал имя, но в тексте от Whisper его нет — команда не выполняется.
    audio = np.concatenate([silence(300), speech(WAKE, 200), speech(5004, 900), silence(1200)])
    h = Harness(audio).run()
    assert h.stt.calls == [5004]
    assert h.handled == []


def test_wake_check_can_be_disabled() -> None:
    audio = np.concatenate([silence(300), speech(WAKE, 200), speech(5004, 900), silence(1200)])
    h = Harness(audio, settings=VoiceSettings(verify_wake_word=False)).run()
    assert h.handled == ["Сделай тише."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Джарвис, открой", True), ("Jarvis, open", True), ("Джервис, привет", True), ("Сделай тише", False)],
)
def test_mentions_name(text: str, expected: bool) -> None:
    loop = Harness(silence(100)).loop
    assert loop.mentions_name(text) is expected


def test_speech_without_name_is_ignored() -> None:
    audio = np.concatenate([silence(300), speech(5002, 800), silence(1500)])
    h = Harness(audio).run()
    assert h.handled == []
    assert h.stt.calls == []  # без имени Whisper не запускается


def test_push_to_talk() -> None:
    audio = np.concatenate([silence(300), speech(5002, 800), silence(1500)])
    h = Harness(audio)
    h.loop.push_to_talk()
    h.run()
    assert h.handled == ["Сделай громче."]
    assert h.speech.stops == 1 and h.speech.sounds == 1


def test_push_to_talk_timeout() -> None:
    audio = np.concatenate([silence(4000), speech(5002, 800), silence(1500)])
    h = Harness(audio)
    h.loop.push_to_talk()
    h.run()
    assert h.handled == []  # за 3 секунды ожидания речи не было
    assert h.loop.state is VoiceState.IDLE


def test_follow_up_without_name() -> None:
    audio = np.concatenate(
        [speech(WAKE, 300), speech(5001, 700), silence(1500), speech(5002, 700), silence(1500)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Открой ютуб.", "Сделай громче."]


def test_no_follow_up_after_unknown_command() -> None:
    # После «Не знаю такой команды» окно продолжения не открывается: иначе разговор
    # рядом или эхо ответа получали бы ответ за ответом.
    audio = np.concatenate(
        [speech(WAKE, 300), speech(5001, 700), silence(1500), speech(5002, 700), silence(1500)]
    )
    h = Harness(audio, understood=False).run()
    assert h.handled == ["Открой ютуб."]
    assert h.loop.state is VoiceState.IDLE


def test_end_of_listening_is_reported_once() -> None:
    # Когда окно продолжения закрылось, консоль должна узнать, что ассистент снова ждёт имя.
    audio = np.concatenate([speech(WAKE, 300), speech(5001, 700), silence(5000)])
    h = Harness(audio).run()
    kinds = [kind for kind, _ in h.status.events]
    assert kinds[-2:] == ["listening", "idle"]
    assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))  # без повторов подряд


def test_follow_up_window_expires() -> None:
    audio = np.concatenate(
        [speech(WAKE, 300), speech(5001, 700), silence(4500), speech(5002, 700), silence(1500)]
    )
    h = Harness(audio).run()
    assert h.handled == ["Открой ютуб."]


def test_follow_up_counts_from_end_of_reply() -> None:
    # Ответ звучит ~2,5 с (80 блоков); окно в 3 с начинается после него.
    audio = np.concatenate(
        [speech(WAKE, 300), speech(5001, 700), silence(4500), speech(5002, 700), silence(1500)]
    )
    h = Harness(audio, speech_out=FakeSpeech(speak_blocks=80)).run()
    assert h.handled == ["Открой ютуб.", "Сделай громче."]


def test_half_duplex_ignores_own_speech() -> None:
    # Пока ассистент говорит (100 блоков ≈ 3,2 с), фраза с именем не слушается.
    audio = np.concatenate(
        [
            speech(WAKE, 300),
            speech(5001, 700),
            silence(700),
            speech(WAKE, 300),
            speech(5003, 700),
            silence(5000),
        ]
    )
    h = Harness(audio, speech_out=FakeSpeech(speak_blocks=100)).run()
    assert h.handled == ["Открой ютуб."]


def test_hallucination_and_silence_are_not_commands() -> None:
    audio = np.concatenate([speech(WAKE, 300), speech(6666, 700), silence(1500)])
    h = Harness(audio).run()
    # Фейковый STT не фильтрует; фильтр «галлюцинаций» проверяется в test_voice_components.
    assert h.handled == ["Субтитры сделал DimaTorzok"]
    empty = Harness(np.concatenate([speech(WAKE, 300), speech(4999, 700), silence(1500)])).run()
    assert empty.handled == []  # STT ничего не распознал


def test_hold_mode() -> None:
    audio = np.concatenate([speech(5002, 900), silence(300)])
    h = Harness(audio, settings=VoiceSettings(push_to_talk_mode="hold"))
    h.loop.hold_start()
    h.loop.handle_events()
    for block in blocks(audio):
        h.loop.feed(block)
    h.loop.hold_end()
    h.loop.handle_events()
    assert h.handled == ["Сделай громче."]


def test_interrupt_returns_to_idle() -> None:
    audio = silence(500)
    h = Harness(audio)
    h.loop.push_to_talk()
    h.loop.interrupt()
    h.run()
    assert h.loop.state is VoiceState.IDLE
    assert h.speech.stops >= 1


def test_status_events() -> None:
    audio = np.concatenate([speech(WAKE, 300), speech(5001, 700), silence(1500)])
    h = Harness(audio).run()
    kinds = [kind for kind, _ in h.status.events]
    assert kinds.index("recognizing") < kinds.index("recognized") < kinds.index("latency")
    assert kinds.index("latency") < kinds.index("listening")
    latency = dict(h.status.events)["latency"]
    assert "мс от конца речи: пауза 512 + ожидание текста" in latency  # 500 мс → 16 блоков по 32
    assert h.status.results == ["Открой ютуб."]


def test_waiting_for_wake_word_uses_little_cpu() -> None:
    """ТЗ: в ожидании имени нагрузка < 5%. 10 с тишины должны обрабатываться за < 0,5 с CPU."""
    audio = silence(10_000)
    loop = VoiceLoop(
        source=FakeSource(audio),
        vad=SileroVAD(),
        segmenter=SpeechSegmenter(),
        spotter=FakeSpotter(),
        stt=FakeSTT({}),
        handle_text=lambda text, conf: None,
        speech=FakeSpeech(),
        normalizer=Normalizer(["джарвис"]),
        settings=VoiceSettings(),
    )
    started = time.process_time()
    loop.run(stop_when_exhausted=True)
    cpu = time.process_time() - started
    assert cpu < 0.05 * len(audio) / SAMPLE_RATE, f"CPU {cpu:.2f} с на 10 с звука"


@pytest.mark.parametrize("value", [0, 300])
def test_silence_and_quiet_noise_do_nothing(value: int) -> None:
    h = Harness(np.full(SAMPLE_RATE * 3, value, dtype=np.int16)).run()
    assert h.handled == [] and h.stt.calls == []


# --- «Стоп» / «отмена» ----------------------------------------------------------------


def test_stop_button_during_task_does_not_start_followup() -> None:
    h = Harness(np.concatenate([silence(500), speech(WAKE, 300), speech(5001, 700), silence(1200)]))
    h.task = lambda text: h.loop.interrupt()
    h.run()
    assert h.handled == ["Открой ютуб."]
    assert h.loop.state is VoiceState.IDLE
    assert "listening" not in [kind for kind, _ in h.status.events]


def test_stop_word_cancels_running_task() -> None:
    # Задача ждёт, пока её прервут. «Стоп» прерывает её; продолжение без имени после этого
    # не слушается, а следующее обращение по имени снова работает.
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(800),
            speech(STOP, 400), silence(1000),
            speech(5002, 700), silence(1500),
            speech(WAKE, 300), speech(5001, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio, stop=True)
    interrupted: list[bool] = []

    def task(text: str) -> None:
        if not interrupted:
            interrupted.append(h.stopped.wait(timeout=5))

    h.task = task
    h.run()
    assert interrupted == [True]
    assert ("stopped", "стоп") in h.status.events and h.speech.stops >= 1
    assert h.handled == ["Открой ютуб.", "Открой ютуб."]
    assert 5002 not in h.stt.calls


def test_stop_inside_other_speech_does_not_cancel() -> None:
    # «Стоп» посреди фразы (разговор рядом, ответ ассистента) задачу не прерывает.
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(800),
            speech(STOP, 300), speech(5003, 600), silence(1000),
        ]
    )  # fmt: skip
    h = Harness(audio, stop=True)
    h.task = lambda text: wait_until(lambda: h.source.exhausted, timeout=5)
    h.run()
    assert h.source.exhausted and not h.stopped.is_set()
    assert all(kind != "stopped" for kind, _ in h.status.events)


class BorrowingConfirmer:
    """Голосовое подтверждение: пока listening, оно само слушает микрофон."""

    def __init__(self, listening: bool = False) -> None:
        self.listening = listening

    def confirm(self, question: str) -> bool:
        return False


def test_confirmation_keeps_microphone() -> None:
    # Пока подтверждение ждёт «да/нет», цикл не читает микрофон; потом снова слушает «стоп».
    audio = np.concatenate(
        [speech(WAKE, 300), speech(5001, 700), silence(800), speech(STOP, 400), silence(1000)]
    )
    confirmer = BorrowingConfirmer()
    h = Harness(audio, stop=True, confirmer=confirmer)
    taken: list[int] = []

    def task(text: str) -> None:
        confirmer.listening = True  # задача спрашивает «да/нет» голосом
        time.sleep(0.05)  # цикл замечает это на следующем блоке
        before = h.source.reads
        time.sleep(0.2)
        taken.append(h.source.reads - before)
        confirmer.listening = False
        h.stopped.wait(timeout=5)

    h.task = task
    h.run()
    assert taken == [0]
    assert h.stopped.is_set()


@pytest.mark.parametrize(("stop", "handled"), [(True, 1), (False, 2)], ids=["слушает стоп", "без стоп-слов"])
def test_stop_while_assistant_speaks(stop: bool, handled: int) -> None:
    # Ответ звучит 60 блоков (~1,9 с); «Стоп» посреди него обрывает речь, и продолжение без
    # имени уже не слушается. Без распознавателя стоп-слов «Сделай громче» — продолжение.
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(900),
            speech(STOP, 400), silence(2000),
            speech(5002, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio, speech_out=FakeSpeech(speak_blocks=60), stop=stop).run()
    assert len(h.handled) == handled
    assert (("stopped", "стоп") in h.status.events) is stop
    assert h.loop.state is (VoiceState.IDLE if stop else VoiceState.LISTENING)


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ([("стоп", 0.95)], True),
        ([("отмена", 0.9)], True),
        ([("джарвис", 0.9), ("стоп", 0.95)], True),
        ([("хватит", 0.85), ("хватит", 0.9)], True),
        ([("стоп", 0.6)], False),  # неуверенно
        ([("стоп", 0.95), ("[unk]", 1.0)], False),  # и что-то ещё
        ([("хорошо", 0.9), ("стоп", 0.95)], False),  # слово-приманка: обычная речь
        ([("джарвис", 0.95)], False),
        ([], False),
    ],
)
def test_is_stop(words: list[tuple[str, float]], expected: bool) -> None:
    loop = Harness(silence(100)).loop
    heard = SpotResult(" ".join(w for w, _ in words), tuple(words))
    assert loop.is_stop(heard) is expected


def test_stop_threshold_is_separate_from_name() -> None:
    settings = VoiceSettings(wake_confidence=0.95, stop_confidence=0.7)
    loop = Harness(silence(100), settings=settings).loop
    assert loop.is_stop(SpotResult("стоп", (("стоп", 0.75),)))
    assert not loop.is_stop(SpotResult("стоп", (("стоп", 0.65),)))


def test_pause_ignores_name_and_hotkey() -> None:
    audio = np.concatenate([silence(300), speech(WAKE, 300), speech(5001, 700), silence(1200)])
    h = Harness(audio)
    h.loop.set_paused(True)
    h.loop.push_to_talk()
    h.run()
    assert h.handled == [] and h.stt.calls == []
    assert h.loop.paused
    assert ("paused", "") in h.status.events
    assert h.source.exhausted  # звук читается, чтобы не копился в очереди


def test_resume_after_pause_listens_again() -> None:
    audio = np.concatenate([silence(300), speech(WAKE, 300), speech(5001, 700), silence(1200)])
    h = Harness(audio)
    h.loop.set_paused(True)
    h.loop.set_paused(False)
    h.run()
    assert h.handled == ["Открой ютуб."]
    assert not h.loop.paused
    states = [state for state, _ in h.status.events]
    assert states.index("paused") < len(states) - 1 - states[::-1].index("idle")


# --- Стоп-фраза в ожидании команды, в покое, кнопкой, во время задачи из текста ----------


def test_stop_phrase_while_waiting_for_command() -> None:
    # «Джарвис» → сигнал → «Стоп»: прослушивание кончается, в конвейер ничего не уходит
    # (раньше «стоп» ставил музыку на паузу), продолжение без имени не слушается.
    audio = np.concatenate(
        [
            silence(300), speech(WAKE, 500), silence(1000),
            speech(5006, 500), silence(1500),
            speech(5002, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio).run()
    assert h.handled == [] and h.stopped.is_set()
    assert ("stopped", "Стоп.") in h.status.events
    assert all(kind != "recognized" for kind, _ in h.status.events)
    assert h.loop.state is VoiceState.IDLE and 5002 not in h.stt.calls


def test_stop_phrase_ends_follow_up() -> None:
    # После ответа ассистент ждёт продолжение; «Хватит!» его обрывает.
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(1500),
            speech(5007, 500), silence(1500),
            speech(5002, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio).run()
    assert h.handled == ["Открой ютуб."]
    assert ("stopped", "Хватит!") in h.status.events and h.speech.stops >= 1
    assert 5002 not in h.stt.calls


def test_name_and_stop_without_whisper() -> None:
    # «Джарвис, стоп»: «стоп» есть в грамматике имени — Vosk слышит всё сразу, Whisper не нужен.
    audio = np.concatenate([silence(300), speech(WAKE, 300), speech(STOP, 400), silence(1200)])
    spotter = WordsSpotter({WAKE: ("джарвис", 0.95), STOP: ("стоп", 0.9)})
    h = Harness(audio, spotter=spotter).run()  # type: ignore[arg-type]
    assert h.stopped.is_set() and ("stopped", "джарвис стоп") in h.status.events
    assert h.stt.calls == [] and h.handled == []


def test_name_and_stop_word_outside_name_grammar() -> None:
    # «Джарвис, отмена»: «отмены» нет в грамматике имени — фразу распознаёт Whisper.
    audio = np.concatenate([silence(300), speech(WAKE, 300), speech(5008, 500), silence(1200)])
    h = Harness(audio).run()
    assert h.stt.calls == [5008] and h.handled == []
    assert ("stopped", "Отмена.") in h.status.events


def test_stop_command_is_not_a_stop_phrase() -> None:
    loop = Harness(silence(100)).loop
    assert not loop.is_stop(SpotResult("отмени [unk]", (("отмени", 0.95), ("[unk]", 1.0))))


class InterruptingSTT(FakeSTT):
    """Пока фраза распознаётся, пользователь нажимает «Стоп»."""

    def __init__(self, loop: VoiceLoop | None = None) -> None:
        super().__init__(SCRIPT)
        self.loop = loop

    def transcribe(self, audio: np.ndarray) -> object:  # type: ignore[override]
        if self.loop is not None:
            self.loop.interrupt()
        return super().transcribe(audio)


def test_stop_button_while_phrase_is_recognized() -> None:
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(1500),
            speech(WAKE, 300), speech(5001, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio)
    stt = InterruptingSTT(h.loop)
    h.loop._stt = stt
    stt_calls: list[int] = []

    def once(audio: np.ndarray) -> object:
        # Стоп нажимают только во время первой фразы.
        stt.loop = None if stt_calls else h.loop
        stt_calls.append(1)
        return InterruptingSTT.transcribe(stt, audio)

    stt.transcribe = once  # type: ignore[method-assign]
    h.run()
    assert h.handled == ["Открой ютуб."]  # первая фраза распознана, но не выполнена; вторая — да
    assert len(stt_calls) == 2
    assert h.speech.stops >= 1


def test_busy_pipeline_listens_only_for_stop() -> None:
    # Задача из текста ещё выполняется: голосовой цикл в покое слушает только «стоп»,
    # обращение по имени ждёт конца задачи.
    busy = [True]
    audio = np.concatenate(
        [
            silence(300), speech(WAKE, 300), speech(5001, 700), silence(1000),
            speech(STOP, 400), silence(1000),
        ]
    )  # fmt: skip
    h = Harness(audio, stop=True, busy=lambda: busy[0]).run()
    assert h.handled == [] and h.stt.calls == []
    assert h.stopped.is_set() and ("stopped", "стоп") in h.status.events


def test_name_works_again_after_task() -> None:
    # Пока задача из текста идёт (первые 2 с), обращение по имени не слушается; потом — снова да.
    audio = np.concatenate(
        [
            speech(WAKE, 300), speech(5001, 700), silence(1500),
            speech(WAKE, 300), speech(5001, 700), silence(1500),
        ]
    )  # fmt: skip
    h = Harness(audio, stop=True)
    h.loop._busy = lambda: h.loop._clock_ms < 2000
    h.run()
    assert h.handled == ["Открой ютуб."] and h.stt.calls == [5001]
    assert not h.stopped.is_set()


def test_idle_loop_leaves_microphone_to_confirmation() -> None:
    # Команда по горячей клавише спрашивает «да/нет» голосом, а голосовой цикл в покое:
    # пока подтверждение слушает, цикл микрофон не читает.
    confirmer = BorrowingConfirmer(listening=True)
    audio = np.concatenate([speech(WAKE, 300), speech(5001, 700), silence(1500)])
    h = Harness(audio, confirmer=confirmer)
    thread = threading.Thread(target=h.run, daemon=True)
    thread.start()
    time.sleep(0.2)
    assert h.source.reads == 0
    confirmer.listening = False
    thread.join(timeout=10)
    assert h.handled == ["Открой ютуб."]


# --- «Джарвис, стоп» поверх речи ассистента (колонки) --------------------------------------


def echo_spotter(chunks: bool) -> WordsSpotter:
    return WordsSpotter({ECHO: ("[unk]", 1.0), WAKE: ("джарвис", 0.9), STOP: ("стоп", 0.92)}, chunks=chunks)


@pytest.mark.parametrize("chunks", [False, True], ids=["в конце фразы", "по кускам"])
def test_name_and_stop_over_assistant_speech(chunks: bool) -> None:
    # Голос ассистента из колонок не прерывается: VAD видит одну длинную фразу, в которой
    # «Джарвис, стоп» среди чужих слов. Оно засчитывается — сразу по куску, если Vosk его отдал.
    audio = np.concatenate(
        [speech(ECHO, 600), speech(WAKE, 300), speech(STOP, 300), speech(ECHO, 900), silence(800)]
    )
    h = Harness(audio, speech_out=FakeSpeech(speak_blocks=10_000), stop_spotter=echo_spotter(chunks))
    h.speech.say("Длинный ответ")
    h.run()
    assert h.stopped.is_set() and h.speech.stops >= 1
    stopped = [detail for kind, detail in h.status.events if kind == "stopped"]
    assert stopped and "джарвис стоп" in stopped[0]


def test_bare_stop_inside_assistant_speech_is_ignored() -> None:
    # Одно «стоп» среди речи ассистента может быть его же словом — не засчитывается.
    audio = np.concatenate([speech(ECHO, 600), speech(STOP, 300), speech(ECHO, 900), silence(800)])
    h = Harness(audio, speech_out=FakeSpeech(speak_blocks=10_000), stop_spotter=echo_spotter(True))
    h.speech.say("Длинный ответ")
    h.run()
    assert not h.stopped.is_set()


@pytest.mark.parametrize(
    ("words", "over_speech", "expected"),
    [
        ([("[unk]", 1.0), ("джарвис", 0.9), ("стоп", 0.9), ("[unk]", 1.0)], True, True),
        ([("[unk]", 1.0), ("джарвис", 0.9), ("стоп", 0.9), ("[unk]", 1.0)], False, False),
        ([("джарвис", 0.9), ("[unk]", 1.0), ("стоп", 0.9)], True, False),  # не подряд
        ([("джарвис", 0.6), ("стоп", 0.9), ("[unk]", 1.0)], True, False),  # имя неуверенно
        ([("хорошо", 0.9), ("стоп", 0.95)], True, False),
    ],
)
def test_is_stop_over_speech(words: list[tuple[str, float]], over_speech: bool, expected: bool) -> None:
    loop = Harness(silence(100)).loop
    heard = SpotResult(" ".join(w for w, _ in words), tuple(words))
    assert loop.is_stop(heard, over_speech) is expected


def test_live_button_allows_multiple_turns_and_stops_after_silence() -> None:
    audio = np.concatenate(
        [
            silence(400),
            speech(5002, 650),
            silence(2500),
            speech(5003, 680),
            silence(5000),
            speech(5004, 600),
            silence(1200),
        ]
    )
    h = Harness(audio, settings=VoiceSettings(followup_seconds=0, live_timeout=4), understood=False)
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче.", "Который час?"]
    assert h.speech.sounds == 1
    assert [detail for kind, detail in h.status.events if kind == "live"] == ["on", "off"]
    assert h.loop.state is VoiceState.IDLE and not h.loop.live


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("Включи лайв режим", "Выключи лайв режим"),
        ("Включи Live режим", "Выключи Live режим"),
        ("Включи режим лайв", "Выключи режим Live"),
        ("Включи режим диалога", "Заверши диалог"),
        ("Включи в режим диалога", "Выключи режим диалога"),
        ("Включив режим диалога", "Заверши диалог"),
        ("Включи полулайв", "Выключи полу лайв"),
    ],
)
def test_live_start_by_name_end_by_voice_and_ordinary_mode_returns(start: str, end: str) -> None:
    audio = np.concatenate(
        [
            speech(WAKE, 320),
            speech(6001, 960),
            silence(950),
            speech(5002, 710),
            silence(700),
            speech(6002, 760),
            silence(800),
            speech(5003, 650),
            silence(950),
            speech(WAKE, 320),
            speech(5001, 960),
            silence(950),
        ]
    )
    h = Harness(audio)
    h.stt.script = {**SCRIPT, 6001: f"Джарвис, {start}!", 6002: f"{end}."}
    h.run()
    assert h.handled == ["Сделай громче.", "Открой ютуб."]
    assert h.stopped.is_set() and not h.loop.live
    pauses = [detail for kind, detail in h.status.events if kind == "latency"]
    assert "пауза 448" in pauses[0] and "пауза 512" in pauses[1]
    assert h.stt.beams == [None, 1, 1, None]


@pytest.mark.parametrize(
    "phrase",
    ["Включив режим диалога, что я смогу делать?", "Скажи включи в режим диалога", "Не включай Live"],
)
def test_whisper_variants_only_start_live_as_standalone_commands(phrase: str) -> None:
    h = Harness(np.concatenate([silence(300), speech(5002, 800), silence(1500)]))
    h.stt.script = {**SCRIPT, 5002: phrase}
    h.loop.push_to_talk()
    h.run()
    assert h.handled == [phrase] and not h.loop.live


def test_live_barge_interrupts_playback_and_keeps_beginning_of_new_phrase() -> None:
    h = Harness(
        np.concatenate([speech(5002, 640), silence(960), speech(5003, 800), silence(960)]),
        speech_out=FakeSpeech(speak_blocks=200),
        dictation=FakeDictation(),
    )
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче.", "Который час?"]
    assert h.speech.stops >= 1 and h.loop.live and not h.stopped.is_set()
    assert h.stt.speech_ms == [640, 800]
    assert any(state == "partial" and text for state, text in h.status.events)


def test_live_keeps_quiet_first_syllable_when_request_finishes_before_vad_start() -> None:
    h = Harness(silence(64))
    h.loop.start_live()
    h.loop.handle_events()
    for block in blocks(speech(300, 96)):  # тихое начало до порога детектора
        h.loop.feed(block)
    h.loop._after_response(followup=True)
    for block in blocks(np.concatenate([speech(5003, 640), silence(704)])):
        h.loop.feed(block)
    assert h.handled == ["Который час?"]
    assert h.stt.speech_ms == [736]


@pytest.mark.parametrize("with_spotter", [True, False])
def test_live_barge_cancels_pending_request_without_losing_words(with_spotter: bool) -> None:
    h = Harness(
        np.concatenate([speech(5002, 640), silence(736), speech(5003, 800), silence(960)]),
        stop=with_spotter,
        reply=None,
    )
    interrupted: list[bool] = []

    def task(text: str) -> None:
        if not interrupted:
            interrupted.append(h.barged.wait(2))
            h.speech.say("Поздний ответ")

    h.task = task
    h.loop.start_live()
    h.run()
    assert interrupted == [True] and not h.stopped.is_set()
    assert h.handled == ["Сделай громче.", "Который час?"]
    assert h.stt.speech_ms == [640, 800]
    assert h.loop.live and h.loop.state is VoiceState.LISTENING
    assert not h.speech.speaking


def test_live_stop_cancels_pending_task_and_disables_continuation() -> None:
    h = Harness(
        np.concatenate(
            [
                speech(5002, 640),
                silence(736),
                speech(STOP, 350),
                silence(800),
                speech(5003, 640),
                silence(800),
            ]
        ),
        stop=True,
        reply=None,
    )
    h.task = lambda text: h.barged.wait(2)
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче."] and h.stopped.is_set()
    assert h.stt.calls == [5002] and not h.loop.live and h.loop.state is VoiceState.IDLE


def test_live_keeps_listening_after_noise_and_empty_transcript() -> None:
    h = Harness(
        np.concatenate(
            [
                speech(5002, 650),
                silence(960),
                speech(5004, 96),
                silence(750),
                speech(ECHO, 520),
                silence(720),
                speech(5003, 720),
                silence(800),
            ]
        ),
    )
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче.", "Который час?"]
    assert h.stt.calls == [5002, ECHO, 5003] and h.loop.live


def test_live_short_noise_during_speech_does_not_interrupt() -> None:
    h = Harness(
        np.concatenate([speech(5002, 640), silence(960), speech(5004, 96), silence(750)]),
        speech_out=FakeSpeech(speak_blocks=200),
    )
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче."] and not h.speech.stops
    assert h.speech.speaking and h.loop.live


def test_live_timeout_is_counted_from_end_of_audio() -> None:
    h = Harness(
        np.concatenate([speech(5002, 640), silence(3000), speech(5003, 800), silence(500)]),
        settings=VoiceSettings(live_timeout=1),
        speech_out=FakeSpeech(speak_blocks=65),
    )
    h.loop.start_live()
    h.run()
    assert h.handled == ["Сделай громче.", "Который час?"]


def test_live_pause_and_manual_stop_never_resume_open_microphone() -> None:
    for how in ("pause", "stop"):
        h = Harness(silence(100))
        h.loop.start_live()
        h.loop.handle_events()
        for block in blocks(speech(5002, 450)):
            h.loop.feed(block)
        assert h.loop.state is VoiceState.CAPTURING
        if how == "pause":
            h.loop.set_paused(True)
            h.loop.start_live()  # кнопка во время паузы ничего не делает
            h.loop.set_paused(False)
        else:
            h.loop.interrupt()
        h.loop.handle_events()
        for block in blocks(np.concatenate([silence(900), speech(5003, 800), silence(900)])):
            h.loop.feed(block)
        assert not h.loop.live and not h.loop.paused and not h.handled
        assert h.loop.state is VoiceState.IDLE


def test_live_does_not_restart_if_interrupted_during_recognition() -> None:
    h = Harness(np.concatenate([speech(5002, 640), silence(1000), speech(5003, 800), silence(800)]))
    original = h.stt.transcribe

    def stop(audio: np.ndarray, beam_size: int | None = None):
        h.loop.interrupt()
        return original(audio, beam_size)

    h.stt.transcribe = stop
    h.loop.start_live()
    h.run()
    assert not h.loop.live and not h.handled and h.stt.calls == [5002]


def test_live_update_timeout_uses_elapsed_silence() -> None:
    h = Harness(silence(64))
    h.loop.start_live()
    h.loop.handle_events()
    for block in blocks(silence(11000)):
        h.loop.feed(block)
    assert h.loop.live
    h.loop.set_live_timeout(10)
    h.loop.handle_events()
    h.loop.feed(silence(32))
    assert not h.loop.live


@pytest.mark.parametrize("words,phase", [
    ("Пауза.", "paused"), ("Продолжай.", "running"), ("Дальше.", "running"),
    ("Лучше двадцать, а не тридцать.", "steer"), ("Стоп.", "stop"),
])
def test_control_in_flight_keeps_full_whisper_recording(words: str, phase: str) -> None:
    from assistant.live.task import LiveSession

    h = Harness(silence(500), reply=None)
    h.stt.script = {5380: words}
    session = LiveSession()
    h.loop._session = session
    h.loop._start_live()
    h.loop._set_state(VoiceState.PROCESSING)
    task = session.begin("once", threading.Event(), h.speech.say)
    task.present(["Открыть файл"])
    if words == "Продолжай.":
        task.control("pause")
    if words == "Дальше.":
        task.index = 1
        task._guiding = True
    h.loop._on_stop = lambda: task.control("stop")
    for block in blocks(np.concatenate([silence(400), speech(5380, 736), silence(850)])):
        if h.loop._live_block(block, False, working=True):
            break
    assert h.stt.calls == [5380] and h.stt.speech_ms == [736] and h.stt.beams == [1]
    assert not h.barged.is_set() and not h.handled
    if phase == "steer":
        assert task.cancel.is_set() and task.finish(False) == words
    elif phase == "stop":
        assert not h.loop.live and task.cancel.is_set()
    else:
        assert task.snapshot()["phase"] == phase and task.active
        assert not task._hearing
