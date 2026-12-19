"""Распознавание в паузе Live. Реальный WhisperSTT с подменой только самого вычисления."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from assistant.audio.wakeword import SpotResult
from assistant.config import SttConfig
from assistant.stt.whisper_stt import Transcript, WhisperSTT
from assistant.voice import VoiceState
from tests.conftest import wait_until
from tests.test_voice_loop import Harness
from tests.voice_fakes import STOP, FakeDictation, FakeVAD, blocks, silence, speech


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


def test_whisper_starts_before_vosk_finishes_the_block_without_changing_the_overlay(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    order = []
    spotter = live.loop._stop_spotter
    assert spotter is not None
    accept = spotter.accept

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        started.set()
        return Transcript("Сделай громче.", 1)

    def spot(block: np.ndarray) -> SpotResult | None:
        if block[0] == 123:
            order.append(started.wait(2))
        return accept(block)

    monkeypatch.setattr(spotter, "accept", spot)
    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    live.loop._dictation = FakeDictation()
    feed(live, speech(5002, 640), silence(160), speech(123, 32))
    assert order == [True] and not live.handled
    assert [text for kind, text in live.status.events if kind == "partial"] == ["сделай", "сделай громче"]
    feed(live, silence(256))
    assert live.handled == ["Сделай громче."]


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
    assert wait_until(lambda: not live.loop._stt._inference_lock.locked())
    started.clear()
    feed(live, speech(5003, 640), silence(192))
    assert started.wait(2) and not live.handled
    assert "recognized" not in dict(live.status.events)
    feed(live, silence(256))
    assert len(calls) == 2 and 5003 not in calls[0] and 5003 in calls[1]
    np.testing.assert_array_equal(calls[1], live.loop._live_segmenter.segment_audio)
    assert live.handled == ["Который час?"]
    assert "Выключи" not in str(live.status.events)


def test_quiet_continuation_replaces_the_draft_without_a_new_speech_start(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = live.loop._stt
    recordings = []

    class QuietEnding(FakeVAD):
        def __call__(self, block: np.ndarray) -> float:
            return 0.4 if block[0] == 888 else super().__call__(block)

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        recordings.append(audio)
        return Transcript("Громкость на десять" if 888 in audio else "Громкость на сто", 1)

    monkeypatch.setattr(stt, "_transcribe", decode)
    live.loop._vad = QuietEnding()
    feed(live, speech(5002, 640), silence(416))
    assert wait_until(lambda: len(recordings) == 1 and not stt._inference_lock.locked())
    feed(live, speech(888, 32), silence(192))
    assert wait_until(lambda: len(recordings) == 2) and not live.handled
    feed(live, silence(256))
    assert live.handled == ["Громкость на десять"]
    np.testing.assert_array_equal(recordings[-1], live.loop._live_segmenter.segment_audio)


def test_last_block_at_length_limit_must_still_match_the_entire_recording(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    segmenter = live.loop._live_segmenter
    segmenter.settings = replace(segmenter.settings, max_seconds=0.864)
    live.loop._settings = replace(live.loop._settings, live_beam_size=5)
    calls = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(beam_size)
        return Transcript("Громче" if 5003 in audio else "Выключи компьютер", 1)

    monkeypatch.setattr(live.loop._stt, "_transcribe", decode)
    feed(live, speech(5002, 640), silence(192))
    assert wait_until(lambda: calls == [5]) and not live.handled
    # Продолжение и END пришли в одном блоке. Отдельного события речи уже не будет.
    feed(live, speech(5003, 32))
    assert segmenter.truncated and calls == [5, 5]
    assert live.handled == ["Громче"] and "Выключи" not in str(live.status.events)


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


def test_busy_shared_recognizer_retries_in_the_same_pause(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = live.loop._stt
    calls = []
    started = threading.Event()

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(audio)
        started.set()
        return Transcript("Громче", 1)

    monkeypatch.setattr(stt, "_transcribe", decode)
    with stt._inference_lock:
        feed(live, speech(5002, 640), speech(123, 192), speech(456, 96))
        assert not calls and live.loop._draft is None
    feed(live, speech(789, 32))
    assert started.wait(2) and not live.handled
    feed(live, silence(128))
    assert len(calls) == 1 and live.handled == ["Громче"]
    np.testing.assert_array_equal(calls[0], np.concatenate([speech(5002, 640), speech(123, 192)]))


def test_stale_work_never_queues_or_hides_a_later_correction(
    live: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = live.loop._stt
    started, release, updated = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        calls.append(audio)
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
            return Transcript("Выключи компьютер", 1)
        updated.set()
        return Transcript("Который час?", 1)

    monkeypatch.setattr(stt, "_transcribe", decode)
    try:
        feed(live, speech(5002, 640), silence(192))
        assert started.wait(2)
        feed(live, speech(5003, 224), silence(256), speech(5004, 288), silence(224))
        assert len(calls) == 1 and not live.handled
    finally:
        release.set()
    assert wait_until(lambda: not stt._inference_lock.locked())
    feed(live, silence(32))
    assert updated.wait(2) and not live.handled
    feed(live, silence(192))
    assert len(calls) == 2 and live.handled == ["Который час?"]
    np.testing.assert_array_equal(calls[-1], live.loop._live_segmenter.segment_audio)
    assert "Выключи" not in str(live.status.events)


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
