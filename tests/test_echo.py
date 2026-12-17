"""Эхо колонок и перебивание в режиме Live. Звук воспроизводится в памяти."""

import time

import numpy as np
import pytest

from assistant.audio.capture import BLOCK_SIZE, SAMPLE_RATE, resample, to_int16
from assistant.audio.echo import EchoGuard, Playback
from tests.test_voice_loop import Harness
from tests.voice_fakes import FakeSpeech, blocks, silence, speech


@pytest.mark.parametrize("rate", [16000, 22050, 24000, 48000])
def test_delayed_echo_at_different_volume_and_sample_rate(rate: int) -> None:
    rng = np.random.default_rng(42)
    voice = np.convolve(rng.normal(size=rate), np.ones(8) * 0.05, mode="same").astype(np.float32)
    sample = resample(voice, rate)[4143 : 4143 + BLOCK_SIZE]
    echo = to_int16(sample * 0.4 + rng.normal(0, 0.01, BLOCK_SIZE))
    playing = Playback(voice, rate, time.monotonic() - 0.51, "Готово.")
    guard = EchoGuard()
    assert not guard.filter(echo, playing).any()
    assert not guard.filter(echo, None).any()  # короткий хвост после выключения колонок
    other = to_int16(sample * 0.1 + rng.normal(0, 0.18, BLOCK_SIZE))
    assert np.array_equal(guard.filter(other, playing), other)
    assert np.array_equal(guard.filter(np.zeros_like(other), playing), np.zeros_like(other))


def test_echo_does_not_cancel_answer_or_send_a_command() -> None:
    class Speaking(FakeSpeech):
        playback: Playback | None = None

    speaker = Speaking()
    h = Harness(silence(32), speech_out=speaker)
    h.loop.start_live()
    h.loop.handle_events()
    audio = np.random.default_rng(34).normal(scale=0.1, size=8192).astype(np.float32)
    speaker.playback = Playback(audio, SAMPLE_RATE, time.monotonic() - 0.6, "Сделай громче.")
    speaker.remaining = 100
    for block in blocks(np.concatenate([silence(640), to_int16(audio * 0.6), silence(850)])):
        h.loop.feed(block)
    assert not h.speech.stops and h.loop.live and not h.stt.calls
    # Страховка при искажении звука до неузнаваемости — сравнить и распознанный текст.
    for block in blocks(np.concatenate([speech(5002, 650), silence(850)])):
        h.loop.feed(block)
    assert h.stt.calls == [5002] and not h.handled


def test_mixed_speech_removes_aligned_echo_instead_of_muting_new_speaker() -> None:
    rng = np.random.default_rng(411)
    guard = EchoGuard()
    voice = rng.normal(0, 0.1, size=8192).astype(np.float32)
    playing = Playback(voice, SAMPLE_RATE, time.monotonic() - 0.58, "Ответ")
    # Оценка задержки и усиления микрофона по первым блокам воспроизведения.
    for block in blocks(to_int16(voice[: 6 * BLOCK_SIZE] * 0.5)):
        assert not guard.filter(block, playing).any()
    # Амплитуда эха сравнима с голосом рядом с микрофоном.
    near = rng.normal(0, 0.07, size=BLOCK_SIZE)
    mixed = voice[6 * BLOCK_SIZE : 7 * BLOCK_SIZE] * 0.5 + near
    cleaned = guard.filter(to_int16(mixed), playing)
    assert np.corrcoef(near, cleaned)[0, 1] > 0.98
