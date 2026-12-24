"""Локальный фильтр эха для перебивания ответов в режиме диалога."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from assistant.audio.capture import BLOCK_SIZE, SAMPLE_RATE

# Звук ещё доходит до микрофона, когда проигрыватель уже перешёл к следующей фразе.
_TAIL_SECONDS = 0.8
_WINDOW = np.hanning(BLOCK_SIZE).astype(np.float32)
_DECAY = np.power(0.6, np.arange(6, -1, -1) / 2).astype(np.float32)[:, None]
# Маленькие динамики и шумоподавление микрофона сильнее ослабляют низкие частоты.
_HIGHPASS = np.minimum(np.fft.rfftfreq(BLOCK_SIZE, 1 / SAMPLE_RATE) / 1000, 1).astype(np.float32)


@dataclass(frozen=True, eq=False)
class Playback:
    """Ссылка на текущий звук проигрывателя. Микрофон не записывается."""

    audio: np.ndarray
    rate: int
    started: float
    text: str


class EchoGuard:
    """Сопоставляет микрофон с локальной озвучкой, вне аудиоколбэка.

    Вместо общего порога громкости оцениваем задержку и затухание звука из колонок.
    Когда поверх него заговорили, вычитаем совпадающий сигнал, сохраняя речь человека.
    При сильном отражении звука или перегрузке микрофона возможны ошибки.
    """

    def __init__(self) -> None:
        self._current: _Reference | None = None
        self._previous: _Reference | None = None
        self._tail_until = 0.0
        self.suppressed = False

    @property
    def texts(self) -> tuple[str, ...]:
        """Фразы, которые ещё могут звучать в микрофоне на границе предложений."""
        return tuple(
            ref.playing.text for ref in (self._previous, self._current)
            if ref is not None and ref.playing.text and (ref is self._current or not ref.finished)
        )

    def filter(self, block: np.ndarray, playing: Playback | None) -> np.ndarray:
        now = time.monotonic()
        original = block
        if self._current is not None and playing is not self._current.playing:
            self._current.finish(now)
            self._previous, self._current = self._current, None
            self._tail_until = now + _TAIL_SECONDS
        if self._previous is not None:
            if playing is self._previous.playing:
                self._current, self._previous = self._previous, None
            elif now > self._tail_until or self._previous.finished:
                self._previous = None
            else:
                block = self._previous.filter(block, now)
        if playing is not None:
            if self._current is None:
                self._current = _Reference(playing)
            block = self._current.filter(block, now)
        self.suppressed = block is not original and not block.any()
        return block


class _Reference:
    """Привязка одной фразы проигрывателя к звуку в микрофоне."""

    def __init__(self, playing: Playback) -> None:
        self.playing = playing
        self._delays = np.empty(0)
        self._start = 0
        self._candidate: int | None = None
        self._position: int | None = None
        self._gains: deque[float] = deque(maxlen=24)
        self._direct_gains: deque[float] = deque(maxlen=5)
        self._direct_until = 0
        self._average = 0.0
        self._overlap = 0
        self._direct = 0
        audio = playing.audio
        if playing.rate != SAMPLE_RATE:
            indices = np.arange(0, len(audio), playing.rate / SAMPLE_RATE)
            audio = np.interp(indices, np.arange(len(audio)), audio)
        samples = np.asarray(audio, dtype=np.float32)
        # Единичная средняя мощность. Оригинальный буфер проигрывателя не меняем.
        normalized = samples / max(float(np.sqrt(np.mean(samples * samples))), 1e-6)
        # Первое и последнее слова могут пересекать границу блока микрофона.
        self._reference = np.pad(normalized, BLOCK_SIZE)

    def finish(self, now: float) -> None:
        """После перебивания оставляем в фильтре только ту часть, которая успела прозвучать."""
        end = BLOCK_SIZE + max(0, round((now - self.playing.started) * SAMPLE_RATE))
        if end + BLOCK_SIZE < len(self._reference):
            self._reference = self._reference[: end + BLOCK_SIZE]
            self._reference[end:] = 0  # это наша копия, исходный звук не меняем

    @property
    def finished(self) -> bool:
        return self._position is not None and self._position >= len(self._reference) - BLOCK_SIZE

    def _novelty(self, mic: np.ndarray, position: int) -> float:
        """Доля сигнала на частотах, которых почти нет в озвучке."""
        # В комнате и при автоусилении амплитуда и фаза меняются сильнее, чем спектр.
        # Для отражений сохраняем затухающие частоты последних десятков миллисекунд.
        # Окно Ханна затухает по краям. Перекрываем соседние окна наполовину,
        # иначе короткий звук на стыке и его отражение выглядят как два голоса.
        hop = BLOCK_SIZE // 2
        count = min(len(_DECAY), position // hop + 1)
        end = position + BLOCK_SIZE
        recent = self._reference[position - (count - 1) * hop : end]
        frames = np.lib.stride_tricks.sliding_window_view(recent, BLOCK_SIZE)[::hop]
        spectra = np.abs(np.fft.rfft(frames * _WINDOW))
        spectrum = (spectra * _DECAY[-count:]).max(axis=0)
        sound = np.abs(np.fft.rfft(mic * _WINDOW))
        sound /= max(float(np.linalg.norm(sound)), 1e-8)
        filtered = spectrum * _HIGHPASS
        filtered /= max(float(np.linalg.norm(filtered)), 1e-8)
        original = spectrum / max(float(np.linalg.norm(spectrum)), 1e-8)
        closest = filtered if sound @ filtered > sound @ original else original
        return float(np.linalg.norm(np.maximum(0, sound - 2 * closest)))

    def _track(self, mic: np.ndarray, ref: np.ndarray, start: int) -> float:
        # Немного усиливаем высокие частоты, чтобы одинаковые гласные не давали
        # сильных ложных совпадений. Следим за постоянной задержкой прямого звука.
        x, y = np.empty_like(mic), np.empty_like(ref)
        x[0] = y[0] = 0
        x[1:] = mic[1:] - 0.90 * mic[:-1]
        y[1:] = ref[1:] - 0.90 * ref[:-1]
        power = np.cumsum(np.r_[0.0, y * y], dtype=np.float64)
        windows = np.maximum(power[len(x):] - power[:-len(x)], 1e-8)
        corr = np.correlate(y, x, mode="valid") / np.sqrt(max(float(x @ x), 1e-8) * windows)
        peak = float(np.max(np.abs(corr)))
        # Каждая позиция соответствует задержке между выходом и входом. Старые
        # оценки смещаются на один блок микрофона, даже если его прочитали позже.
        delta = self._start - start
        incoming, old = max(0, delta), max(0, -delta)
        n = min(len(self._delays) - old, len(corr) - incoming)
        if n > 0:
            corr[incoming : incoming + n] += 0.76 * self._delays[old : old + n]
        self._start, self._delays = start, corr
        best = int(np.abs(corr).argmax())
        pos = start + best
        confidence = abs(corr[best])
        # В гулкой комнате пик бывает слабым, но следует за голосом несколько
        # блоков подряд. Отдельная похожая гласная пользователя этого не даёт.
        repeated = self._candidate is not None and abs(pos - self._candidate) <= 8
        self._candidate = pos if confidence > 0.45 else None
        if n <= 0 or peak < 0.22 or (confidence < 0.86 and not repeated):
            return peak
        # Позднее отражение не должно сдвигать уже найденный прямой сигнал.
        if self._position is not None and abs(pos - self._position) > 8:
            if pos < self._position or confidence <= 1.24:
                return peak
            self._gains.clear()
            self._direct_gains.clear()
            self._average = 0.0
            self._overlap = self._direct = 0
        self._position = pos
        return peak

    def filter(self, block: np.ndarray, now: float) -> np.ndarray:
        size = len(block)
        self._start += size
        if self._candidate is not None:
            self._candidate += size
        if self._position is not None:
            self._position += size
        if self.finished:
            return block
        self._overlap = max(0, self._overlap - 1)
        # Открытие устройства, буферы Windows и звук в комнате дают разную задержку.
        at = int((now - self.playing.started) * SAMPLE_RATE) + BLOCK_SIZE
        start = max(0, at - SAMPLE_RATE)
        ref = self._reference[start : max(0, at + SAMPLE_RATE // 10)]
        if len(ref) < size:
            return block
        mic = block.astype(np.float32)
        mic -= mic.mean()
        energy = float(mic @ mic)
        if not energy:
            return block

        peak = self._track(mic, ref, start)
        if self._position is None or not start <= self._position <= start + len(ref) - size:
            return np.zeros_like(block) if peak > 0.76 else block

        offset = self._position - start
        left = max(0, offset - 5)
        right = min(len(ref) - size, offset + 5)
        sub = ref[left : right + size]
        corr = np.correlate(sub, mic, mode="valid")
        power = np.cumsum(np.r_[0.0, sub * sub], dtype=np.float64)
        windows = np.maximum(power[size:] - power[:-size], 1e-8)
        scores = np.abs(corr) / np.sqrt(energy * windows)
        idx = int(scores.argmax())
        score = scores[idx]
        aligned = left + idx
        if self._position > self._direct_until:
            self._direct_gains.clear()
        if score > 0.6 and windows[idx] > 3:
            self._gains.append(float(np.sqrt(energy / windows[idx])))
            # Усиление со знаком оцениваем только по почти точным совпадениям
            # на одной и той же задержке, пока человек ещё не перебил ответ.
            if score > 0.995 and aligned == offset:
                self._direct_until = self._position + SAMPLE_RATE // 2
                self._direct_gains.append(float((block @ ref[offset : offset + size]) / windows[idx]))
        novelty = self._novelty(mic, start + aligned)
        # Стабильный прямой сигнал можно вычесть даже у двух похожих голосов.
        self._direct = 5 if score > 0.94 else max(0, self._direct - 1)
        level = 1.0
        if len(self._gains) >= 2 or (self._direct and self._gains):
            # В коротких паузах ещё слышны отражения двух предыдущих блоков.
            recent = ref[max(0, aligned - 2 * size) : aligned + size]
            expected = 0.65 * windows[idx] + 0.35 * float(recent @ recent) * size / len(recent)
            self._average = 0.9 * self._average + 0.1 * expected
            level = np.sqrt(energy / (max(expected, 0.22 * self._average) + 1)) / median(self._gains)
        # В затухающем хвосте даже слабый фоновый шум меняет спектр. При
        # сильном эхе одного скачка громкости тоже недостаточно. Ищем новый
        # сигнал хотя бы в половину уровня текущего звука с поправкой на усиление.
        if novelty * min(level, 1.5) > 0.5 or (self._direct and level > 1.4 and score < 0.78):
            self._overlap = 6  # ~190 мс даём пройти и более тихим звукам слова
        if self._overlap and len(self._direct_gains) >= 3 and score < 0.995:
            # Во время перебивания самый похожий фрагмент уже может принадлежать
            # человеку. Вычитаем голос по прежней задержке и усилению, чтобы не
            # заглушать тихие слоги. Если сигнал стал заметно громче, оценка устарела.
            residual = block - median(self._direct_gains) * ref[offset : offset + size]
            if float(residual @ residual) < 1.05 * energy:
                return np.clip(residual, -32768, 32767).astype(block.dtype)
        if not self._overlap or score > 0.9 or (not self._direct and novelty < 0.16):
            return np.zeros_like(block)
        if score < 0.25:
            return block
        residual = mic - (corr[idx] / windows[idx]) * ref[aligned : aligned + size]
        return np.clip(residual, -32768, 32767).astype(block.dtype)
