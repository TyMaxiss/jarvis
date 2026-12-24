"""Эхо колонок и перебивание в режиме Live. Звук воспроизводится в памяти."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from assistant.audio import echo as echo_module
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


class Speaking(FakeSpeech):
    playback: Playback | None = None


def test_echo_does_not_cancel_answer_or_send_a_command() -> None:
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


@pytest.mark.parametrize("gain", [0.14, -0.27])
def test_direct_echo_keeps_quiet_parts_of_an_interruption(
    gain: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(216)
    size = BLOCK_SIZE
    source = rng.normal(0, 0.12, 16 * size)
    playing = Playback(source, SAMPLE_RATE, 0, "Сейчас расскажу подробнее.")
    guard = EchoGuard()
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    # Сначала в микрофоне только ответ. В перебивании чередуются громкие и тихие звуки.
    near = rng.normal(size=len(source))
    near[: 8 * size] = 0
    near[8 * size :] *= np.repeat([0.08, 0.007, 0.08, 0.008, 0.077, 0.009, 0.085, 0.006], size)
    for i, block in enumerate(blocks(to_int16(source * gain + near))):
        now = (i + 4) * size / SAMPLE_RATE
        cleaned = guard.filter(block, playing)
        if i < 8:
            assert not cleaned.any()
        else:
            expected = to_int16(near[i * size : (i + 1) * size])
            assert np.std(cleaned.astype(np.float32) - expected) < 0.05 * np.std(expected)


@pytest.mark.parametrize("next_sentence", [True, False])
def test_speaker_delay_across_a_sentence_boundary(
    monkeypatch: pytest.MonkeyPatch, next_sentence: bool,
) -> None:
    """Даже через 600 мс слышен конец первой фразы. Слушать пользователя продолжаем."""
    rng = np.random.default_rng(312)
    chunk = BLOCK_SIZE / SAMPLE_RATE
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    guard = EchoGuard()
    length, delay = 45, 19
    first = Playback(rng.normal(0, 0.1, size=length * BLOCK_SIZE), SAMPLE_RATE, 0, "Длинный ответ")
    second = Playback(rng.normal(0, 0.1, size=length * BLOCK_SIZE), SAMPLE_RATE, length * chunk, "Дальше")
    voice = np.concatenate([first.audio, second.audio]) if next_sentence else first.audio
    for i, block in enumerate(blocks(to_int16(voice * 0.7))):
        now = (i + delay) * chunk
        playing = first if now < second.started else (second if next_sentence else None)
        assert not guard.filter(block, playing).any()
    # Сразу после последнего звука из колонок в микрофоне — независимый сигнал.
    now += chunk
    near = to_int16(rng.normal(0, 0.08, size=BLOCK_SIZE))
    np.testing.assert_array_equal(guard.filter(near, None), near)


def test_reflection_of_a_burst_on_the_block_boundary_is_not_another_voice() -> None:
    rng = np.random.default_rng(42)
    size = BLOCK_SIZE
    source = np.zeros(3 * size, dtype=np.float32)
    source[size - 4 : size + 4] = rng.standard_normal(8)
    source += np.convolve(rng.standard_normal(3 * size), np.ones(20) / 60, mode="same")
    # Через 16 мс тот же всплеск слышен в середине следующего блока.
    mic = source[size : 2 * size] + 0.75 * source[size // 2 : size // 2 + size]
    reference = echo_module._Reference(Playback(source, SAMPLE_RATE, 0, "Ответ"))
    assert reference._novelty(mic, 2 * size) < 0.2  # с учётом начального блока тишины


def test_reflections_do_not_cancel_running_live_task(monkeypatch: pytest.MonkeyPatch) -> None:
    # Несколько отражённых копий с разными задержками. Самая громкая периодически
    # заглушает прямой звук, но в микрофоне нет второго голоса.
    rng = np.random.default_rng(318)
    sample = rng.normal(0, 0.06, size=SAMPLE_RATE * 2)
    speaker = Speaking()
    h = Harness(silence(32), speech_out=speaker)
    h.loop.start_live()
    h.loop.handle_events()
    speaker.playback = Playback(sample, SAMPLE_RATE, 0.0, "Уже выполняю.")
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    mic = sample.copy()
    for delay, gain in ((113, 0.72), (497, -0.4), (881, 0.6)):
        mic[delay:] += sample[:-delay] * gain
    mic *= 0.95 + 0.56 * np.sin(np.arange(len(mic)) * 9 / SAMPLE_RATE)
    # Такое же окно 200 мс, как в Live. Даже один громкий блок считаем за речь.
    h.loop._vad = lambda block: float(np.std(block) > 400)
    for i, block in enumerate(blocks(to_int16(mic))):
        now = i * BLOCK_SIZE / SAMPLE_RATE + 0.16
        assert not h.loop._live_block(block, speaking=True, working=True)
    assert not h.barged.is_set() and not speaker.stops and h.loop.live


def test_vad_memory_does_not_count_suppressed_echo_as_an_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(4118)
    audio = rng.normal(0, 0.1, size=BLOCK_SIZE * 24)
    speaker = Speaking()
    h = Harness(silence(32), speech_out=speaker)
    h.loop.start_live()
    h.loop.handle_events()
    speaker.playback = Playback(audio, SAMPLE_RATE, 0.0, "Открываю браузер.")
    speaker.remaining = 100
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    # Силеро ещё выдаёт высокую вероятность речи даже на нескольких нулевых блоках.
    h.loop._vad = lambda _: 0.95
    for i, block in enumerate(blocks(to_int16(audio * 0.3))):
        now = i * BLOCK_SIZE / SAMPLE_RATE + 0.1
        h.loop.feed(block)
    assert not speaker.stops and h.loop.live and not h.loop._segmenter.in_speech


def test_transcript_check_includes_both_sentences_but_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    speaker = Speaking()
    h = Harness(silence(32), speech_out=speaker)
    h.loop.start_live()
    h.loop.handle_events()
    now = 0.0
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    speaker.playback = Playback(silence(320), SAMPLE_RATE, now, "Сделай громче.")
    h.loop.feed(silence(32))
    now = 0.32
    speaker.playback = Playback(silence(320), SAMPLE_RATE, now, "Сейчас посмотрю.")
    h.loop.feed(speech(5002, 32))
    assert h.loop._is_echo("Сделай громче")
    assert h.loop._is_echo("Громче. Сейчас посмотрю!")
    assert not h.loop._is_echo("Сделай тише")
    assert not h.loop._is_echo("Стоп")
    h.loop._reset_audio_state()
    speaker.playback = None
    h.loop.feed(silence(32))
    now = 2.0
    h.loop.feed(speech(5002, 32))
    assert not h.loop._is_echo("Сделай громче")


def test_barge_does_not_filter_words_that_were_never_played(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(815)
    source = rng.normal(0, 0.1, size=BLOCK_SIZE * 24)
    original = source.copy()
    guard = EchoGuard()
    playback = Playback(source, SAMPLE_RATE, 0, "Длинный ответ")
    monkeypatch.setattr(echo_module, "time", SimpleNamespace(monotonic=lambda: now))
    # Колонки успели проиграть 12 блоков, с задержкой в 4 блока.
    for i, block in enumerate(blocks(to_int16(source * 0.4))):
        now = (i + 4) * BLOCK_SIZE / SAMPLE_RATE
        result = guard.filter(block, playback if i < 8 else None)
        if i < 12:
            assert not result.any()
        else:
            np.testing.assert_array_equal(result, block)
    np.testing.assert_array_equal(source, original)
