"""Локальный фильтр эха для перебивания ответов в режиме диалога."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from assistant.audio.capture import SAMPLE_RATE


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
        self._playing: Playback | None = None
        self._reference = np.empty(0, np.float32)
        self._tail_until = 0.0
        self._candidate: int | None = None
        self._position: int | None = None
        self._gains: deque[float] = deque(maxlen=24)
        self._average = 0.0
        self._overlap = 0

    def _begin(self, playing: Playback) -> None:
        self._playing = playing
        audio = playing.audio
        if playing.rate != SAMPLE_RATE:
            indices = np.arange(0, len(audio), playing.rate / SAMPLE_RATE)
            audio = np.interp(indices, np.arange(len(audio)), audio)
        samples = np.asarray(audio, dtype=np.float32)
        # Единичная средняя мощность. Оригинальный буфер проигрывателя не меняем.
        self._reference = samples / max(float(np.sqrt(np.mean(samples * samples))), 1e-6)
        self._candidate = self._position = None
        self._gains.clear()
        self._average = 0.0
        self._overlap = 0

    def filter(self, block: np.ndarray, playing: Playback | None) -> np.ndarray:
        now = time.monotonic()
        if playing is not None:
            self._tail_until = now + 0.3
            if playing is not self._playing:
                self._begin(playing)
        elif self._playing is not None and now > self._tail_until:
            self._playing = None
            self._reference = np.empty(0, np.float32)
        if self._playing is None:
            return block

        size = len(block)
        if self._candidate is not None:
            self._candidate += size
        if self._position is not None:
            self._position += size
        self._overlap = max(0, self._overlap - 1)
        # Открытие устройства, буферы Windows и звук в комнате дают разную задержку.
        at = int((now - self._playing.started) * SAMPLE_RATE)
        start = max(0, at - SAMPLE_RATE)
        ref = self._reference[start : max(0, at + SAMPLE_RATE // 10)]
        if len(ref) < size:
            return block
        mic = block.astype(np.float32)
        mic -= mic.mean()
        energy = float(mic @ mic)
        if not energy:
            return block

        # Нормированная корреляция для всех возможных сдвигов за один проход.
        corr = np.correlate(ref, mic, mode="valid")
        power = np.cumsum(np.r_[0.0, ref * ref], dtype=np.float64)
        windows = np.maximum(power[size:] - power[:-size], 1e-8)
        scores = np.abs(corr) / np.sqrt(energy * windows)
        best = int(scores.argmax())
        peak = scores[best]
        # Даже похожие гласные двух голосов могут совпасть в одном блоке. Для привязки
        # нужны два совпадения с одинаковой задержкой (с допуском в несколько сэмплов).
        if peak > 0.5:
            pos = start + best
            if self._candidate is not None and abs(pos - self._candidate) <= 5:
                if self._position is None or abs(pos - self._position) > 20:
                    self._gains.clear()
                self._position = pos
            self._candidate = pos
        if self._position is None or not start <= self._position < start + len(scores):
            return np.zeros_like(block) if peak > 0.9 else block

        offset = self._position - start
        left = max(0, offset - 4)
        aligned = left + int(scores[left : offset + 5].argmax())
        score = scores[aligned]
        if score > 0.48:
            self._position = start + aligned
            if score > 0.6 and windows[aligned] > 3:
                self._gains.append(float(np.sqrt(energy / windows[aligned])))
        if self._gains:
            # В коротких паузах ещё слышны отражения двух предыдущих блоков.
            recent = windows[max(0, aligned - 2 * size) : aligned + 1].max()
            expected = 0.65 * windows[aligned] + 0.35 * recent
            self._average = 0.9 * self._average + 0.1 * expected
            level = np.sqrt(energy / (max(expected, 0.22 * self._average) + 1))
            if len(self._gains) >= 2 and score < 0.78 and level > 1.4 * median(self._gains):
                self._overlap = 6  # ~190 мс даём пройти и более тихим звукам слова
        if not self._overlap or score > 0.9:
            return np.zeros_like(block) if peak > 0.45 else block
        if score < 0.25:
            return block
        residual = mic - (corr[aligned] / windows[aligned]) * ref[aligned : aligned + size]
        return np.clip(residual, -32768, 32767).astype(block.dtype)
