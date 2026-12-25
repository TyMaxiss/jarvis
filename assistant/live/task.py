"""Одна задача Live. Микрофон, окно и телефон управляют ею, не занимая очередь действий."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any

from assistant.actions.winapi import last_input_tick


class Mode(StrEnum):
    ACT = "act"
    PLAN = "plan"
    GUIDE = "guide"


Control = Callable[[dict[str, Any]], None]
RetryKey = tuple[object, ...]
# Молчание или пропавший интерфейс не должны навсегда занимать очередь ПК.
_MAX_HOLD = 180.0
_MAX_ROWS = 48


class LiveSession:
    """Режим принадлежит источнику команды. Запоздалые кнопки другой задачи игнорируются."""

    def __init__(self, *, mirror: LiveSession | None = None) -> None:
        self.mode = Mode.ACT
        # Задача телефона видна и на самом ПК. Обратной рассылки команд ПК на телефон нет.
        self._mirror = mirror
        self._remote: LiveSession | None = None
        self.on_change: Control | None = None
        self.on_interrupt: Callable[[str], None] | None = None
        self._lock = threading.RLock()
        self._current: LiveTask | None = None

    @property
    def current(self) -> LiveTask | None:
        with self._lock:
            return self._current

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._remote is not None:
                return {**self._remote.snapshot(), "origin": "phone"}
            if self._current:
                return self._current.snapshot()
            return {"id": "", "mode": self.mode.value, "phase": "idle", "steps": [], "index": 0, "note": ""}

    def active_request(self) -> str:
        """Для аварийной остановки с клавиатуры, в том числе при выключенном микрофоне ПК."""
        with self._lock:
            if self._remote is not None:
                return self._remote.active_request()
            task = self._current
            return task.request if task and task.active else ""

    def select(self, mode: str) -> bool:
        with self._lock:
            if not isinstance(mode, str) or mode not in Mode or self._remote:
                return False
            if self._current and not self._current.finished:
                return False
            self.mode = Mode(mode)
            self._current = None
        self._emit()
        return True

    def begin(self, request: str, cancel: threading.Event, say: Callable[[str], None]) -> LiveTask:
        with self._lock:
            task = LiveTask(self.mode, request, cancel, say, self._emit, interrupt=self.on_interrupt)
            self._current = task
        self._emit()
        return task

    def _emit(self) -> None:
        if self.on_change is not None:
            self.on_change(self.snapshot())
        mirror = self._mirror
        if mirror:
            task = self.current
            with mirror._lock:
                if task and not task.finished:
                    mirror._remote = self
                elif mirror._remote is self:
                    mirror._remote = None
                else:
                    return
            mirror._emit()

    def control(self, request: str, action: str, *, index: int = 0, text: str = "") -> bool:
        remote = self._remote
        if remote:
            return remote.control(request, action, index=index, text=text)
        task = self.current
        if task is None or request != task.request:
            return False
        return task.control(action, index=index, text=text)


class LiveTask:
    """Координация между потоком исполнения и кнопками. Ждём только на границе шагов."""

    def __init__(
        self,
        mode: Mode,
        request: str,
        cancel: threading.Event,
        say: Callable[[str], None],
        emit: Callable[[], None],
        *,
        interrupt: Callable[[str], None] | None = None,
        input_tick: Callable[[], int | None] = last_input_tick,
    ) -> None:
        self.mode = mode
        self.request = request
        self.previous = ""
        self.cancel = cancel
        self._say = say
        self._emit = emit
        self._interrupt = interrupt
        self._interrupting = 0
        self._condition = threading.Condition()
        self._paused = False
        self._guiding = False
        self._hearing = False
        self._end = ""
        self._correction = ""
        self._note = ""
        self.titles: list[str] = []
        self.index = 0
        self.waited = 0.0
        self._input = input_tick
        self._tick = input_tick()
        self._revision = 0
        self._issues: list[int] = []
        self._uncertain: set[RetryKey] = set()

    @property
    def active(self) -> bool:
        with self._condition:
            return not self._end and not self.cancel.is_set()

    @property
    def finished(self) -> bool:
        with self._condition:
            return bool(self._end)

    @property
    def revision(self) -> int:
        """После приостановки проверяем, можно ли ещё выполнять прежний шаг."""
        with self._condition:
            return self._revision

    def permits_input(self, revision: int) -> bool:
        """Без ожидания в потоке UI Automation, где устаревший ввод опаснее пропущенного."""
        with self._condition:
            return (
                self.active
                and not self._hearing
                and not self._paused
                and not self._interrupting
                and revision == self._revision
            )

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            phase = self._end or ("paused" if self._paused else "guide" if self._guiding else "running")
            return {
                "id": self.request,
                "mode": self.mode.value,
                "phase": phase,
                "steps": list(self.titles),
                "index": self.index,
                "note": self._note,
                **({"issues": self._issues.copy()} if self._issues else {}),
            }

    def control(self, action: str, *, index: int = 0, text: str = "") -> bool:
        with self._condition:
            if not self.active:
                return False
            if action == "pause" and not self._paused:
                self._paused = True
                self._revision += 1
                self._note = "Задача на паузе"
            elif action == "resume" and self._paused:
                self._paused = False
                self._note = ""
                self._tick = self._input()
            elif action == "next" and self._guiding and not self._paused and index == self.index:
                self._guiding = False
                self._tick = self._input()
            elif action == "steer" and text.strip() and len(text) <= 1000:
                self._correction = " ".join(text.split())
                self.cancel.set()
            elif action == "stop":
                self.cancel.set()
            else:
                return False
            # И голос, и кнопки снимают текущий вопрос и речь. Не останавливаем
            # следующую подсказку, если исполнитель уже ждёт у границы шагов.
            callback = self._interrupt if action != "resume" else None
            if callback:
                self._interrupting += 1
            self._condition.notify_all()
        if callback:
            try:
                callback(action)
            finally:
                with self._condition:
                    self._interrupting -= 1
                    self._condition.notify_all()
        if action not in ("steer", "stop"):
            self._emit()
        return True

    def begin_speech(self) -> bool:
        """Удерживаем оставшиеся шаги до конца голосового уточнения."""
        with self._condition:
            if not self.active or self._hearing:
                return False
            self._hearing = True
            self._revision += 1
            return True

    def end_speech(self, words: str, *, normalized: str = "") -> bool:
        """Короткая команда управляет текущей задачей. Любая другая фраза меняет задание."""
        with self._condition:
            if not self._hearing:
                return False
            normalized = normalized or words.lower().strip(" .!?,…")
            action = ""
            if normalized in ("пауза", "приостанови", "приостанови задачу", "поставь на паузу"):
                action = "pause"
            elif self._paused and normalized in ("продолжай", "продолжить", "продолжи", "возобнови"):
                action = "resume"
            elif self._guiding and normalized in ("дальше", "готово", "следующий шаг", "продолжай"):
                action = "next"
            elif normalized in ("останови задачу", "отмени задачу", "остановить задачу"):
                action = "stop"
            elif words:
                action = "steer"
        if action:
            self.control(action, index=self.index, text=words)
        with self._condition:
            self._hearing = False
            self._condition.notify_all()
        return action == "steer"

    def detect_intervention(self) -> None:
        """Не ждём ответ в потоке UI Automation, в том числе при медленном поиске элемента."""
        if self.mode != Mode.ACT:
            return
        with self._condition:
            tick = self._input()
            if not self.active or self._paused or tick is None or tick == self._tick:
                return
            self._paused = True
            self._revision += 1
            self._note = "Вы используете мышь или клавиатуру. Продолжить задачу?"
        self._emit()

    def checkpoint(self, *, hands_off: bool = False) -> bool:
        """Не начинать следующий шаг во время паузы и не продолжать после отмены."""
        if hands_off:
            self.detect_intervention()
        with self._condition:
            before = time.monotonic()
            while self.active and (self._paused or self._guiding or self._hearing or self._interrupting):
                if time.monotonic() - before >= _MAX_HOLD:
                    self._note = "Не дождался ответа"
                    self.cancel.set()
                    break
                self._condition.wait(0.1)
            self.waited += time.monotonic() - before
            return self.active

    def input_finished(self, *, confirmed: bool = False) -> None:
        """Ввод исполнителя и ответ кнопкой на вопрос не считаются вмешательством."""
        with self._condition:
            if confirmed:
                # Даже мгновенный ответ мог изменить окно и состав его элементов.
                self._revision += 1
            self._tick = self._input()

    def delay(self, seconds: float, *, time_left: Callable[[], float] | None = None) -> bool:
        """Прерываемая задержка. Время на паузе не входит в запрошенный интервал."""
        while seconds > 0:
            if not self.checkpoint() or (time_left is not None and time_left() <= 0):
                return False
            start = time.monotonic()
            if self.cancel.wait(min(seconds, 0.06)):
                return False
            seconds -= time.monotonic() - start
        return self.active

    def issue(self, note: str, *, attempted: bool = True, uncertain: Sequence[RetryKey] = ()) -> None:
        """Старый хвост плана больше не актуален. Сохраняем отметку у проблемного шага."""
        with self._condition:
            if not self.active:
                return
            del self.titles[self.index :]
            if attempted and self.index and self.index not in self._issues:
                self._issues.append(self.index)
            self._uncertain.update(uncertain)
            if not self._paused:
                self._note = note
        self._emit()

    def needs_retry_confirmation(self, keys: Sequence[RetryKey]) -> bool:
        with self._condition:
            return not self._uncertain.isdisjoint(keys)

    def present(self, titles: Sequence[str]) -> int:
        """Один план, полученный за один запрос модели. Индексы шагов сквозные."""
        with self._condition:
            # При перепланировании вычёркиваем не начатые шаги.
            del self.titles[self.index :]
            if len(self.titles) + len(titles) > _MAX_ROWS:
                self._note = "Достигнут предел шагов задачи"
                self.cancel.set()
                return self.index
            self.titles.extend(" ".join(title.split())[:180] for title in titles)
            if not self._paused:
                self._note = ""
            start = self.index
        self._emit()
        return start

    def step(self, index: int) -> bool:
        if not self.checkpoint():
            return False
        with self._condition:
            self.index = index
            self._guiding = self.mode == Mode.GUIDE
            title = self.titles[index - 1]
        self._emit()
        if self.mode == Mode.GUIDE and self.active:
            self._say(f"Шаг {index}. {title}")
        return self.checkpoint()

    def summary(self) -> str:
        if self.mode == Mode.GUIDE:
            return "Подсказки закончились."
        return "План без выполнения. " + " ".join(
            f"{i}. {label.rstrip('.')}." for i, label in enumerate(self.titles, 1)
        )

    def finish(self, ok: bool) -> str:
        """Забирает уточнение ровно один раз, одновременно закрывая старые кнопки."""
        with self._condition:
            self._condition.wait_for(lambda: not self._interrupting)
            self._uncertain.clear()
            if self.index in self._issues and not self.cancel.is_set():
                ok = False
                self._note = "Результат последнего шага не подтверждён"
            self._end = "cancelled" if self.cancel.is_set() else "done" if ok else "failed"
            if self._correction:
                self._note = "Уточнение принято"
            elif self.cancel.is_set() and self._note not in (
                "Не дождался ответа",
                "Достигнут предел шагов задачи",
            ):
                self._note = "Задача остановлена"
            self._condition.notify_all()
            next_text, self._correction = self._correction, ""
        self._emit()
        return next_text
