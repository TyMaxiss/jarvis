"""Распознавание в паузе Live. Реальный WhisperSTT с подменой только самого вычисления."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from assistant.config import SttConfig
from assistant.stt.whisper_stt import Transcript, WhisperSTT
from assistant.voice import VoiceState
from tests.conftest import wait_until
from tests.test_voice_loop import Harness
from tests.voice_fakes import STOP, blocks, silence, speech


def feed(h: Harness, *pieces: np.ndarray) -> None:
    for frame in blocks(np.concatenate(pieces)):
        h.loop.feed(frame)


@pytest.fixture
def live(tmp_path: Path) -> Harness:
    h = Harness(silence(0), stop=True, reply=None)
    h.loop._stt = WhisperSTT(SttConfig(), tmp_path)
    h.loop.start_live()
    h.loop.handle_events()
    return h


def test_recognize_during_pause_but_wait_for_end(live: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    called = threading.Event()
    samples: list[tuple[np.ndarray, int]] = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        samples.append((audio, beam_size))
        called.set()
        return Transcript("Который час?", 9000)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    feed(live, speech(5003, 640), silence(160))
    assert not called.is_set()
    feed(live, silence(32))
    assert called.wait(2)
    feed(live, silence(224))
    assert live.loop.state is VoiceState.CAPTURING and not live.handled
    assert "recognized" not in dict(live.status.events)
    feed(live, silence(32))
    assert live.handled == ["Который час?"] and live.loop.live
    assert len(samples) == 1 and samples[0][1] == 1
    assert np.array_equal(samples[0][0], np.concatenate([speech(5003, 640), silence(192)]))
    latency = dict(live.status.events)["latency"]
    assert "пауза 448" in latency and "9000" not in latency


def test_resuming_the_phrase_discards_the_first_answer(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    started = threading.Event()

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(audio)
        started.set()
        return Transcript("Выключи компьютер" if 5003 not in audio else "Который час?", 1)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    feed(live, speech(5002, 640), silence(384))
    assert started.wait(2)
    feed(live, speech(5003, 640), silence(448))
    assert len(calls) == 2 and 5003 not in calls[0] and 5003 in calls[1]
    assert live.handled == ["Который час?"]
    assert "Выключи" not in str(live.status.events)


@pytest.mark.parametrize("event", ["stop", "pause", "disconnect", "voice-stop"])
def test_cancel_before_end_never_dispatches_a_draft(
    live: Harness, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    started, release = threading.Event(), threading.Event()

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        started.set()
        assert release.wait(5)
        return Transcript("Выключи компьютер", 1)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    try:
        feed(live, speech(STOP if event == "voice-stop" else 5002, 640), silence(192))
        assert started.wait(2)
        if event == "voice-stop":
            feed(live, silence(256))
            assert live.stopped.is_set()
        elif event == "stop":
            live.loop.interrupt()
        elif event == "pause":
            live.loop.set_paused(True)
        else:
            live.loop.close()
        live.loop.handle_events()
        assert not live.loop.live and live.loop._draft is None
    finally:
        release.set()
        live.loop._stt.close()
    assert not live.handled and "recognized" not in dict(live.status.events)


def test_busy_shared_recognizer_skips_preview(live: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    stt = live.loop._stt
    calls = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(beam_size)
        return Transcript("Громче", 1)

    monkeypatch.setattr(stt, "_transcribe", decode)
    with stt._inference_lock:
        feed(live, speech(5002, 640), silence(224))
        assert not calls and live.loop._draft is None
    feed(live, silence(224))
    assert calls == [1] and live.handled == ["Громче"]


def test_stop_while_waiting_for_slow_whisper_does_not_wait_for_it_to_finish(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        started.set()
        assert release.wait(5)
        return Transcript("Сделай громче", 1)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    feed(live, speech(5002, 640), silence(416))
    assert started.wait(2)
    worker = threading.Thread(target=feed, args=(live, silence(32)))
    worker.start()
    try:
        assert wait_until(lambda: live.loop.state is VoiceState.PROCESSING)
        live.loop.interrupt()
        worker.join(timeout=2)
        assert not worker.is_alive() and not live.loop.live
    finally:
        release.set()
        worker.join(timeout=2)
        live.loop._stt.close()
    assert not live.handled and "recognized" not in dict(live.status.events)


def test_transient_failure_retries_after_the_pause(live: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(beam_size)
        if len(calls) == 1:
            raise RuntimeError("test")
        return Transcript("Который час?", 1)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    feed(live, speech(5003, 640), silence(448))
    assert calls == [1, 1] and live.handled == ["Который час?"]
