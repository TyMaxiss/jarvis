"""Свежий экран для одного обращения к модели в Live. Сырые данные не попадают в историю."""

from __future__ import annotations

import base64
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assistant.actions.screen import Screen
from assistant.live.desktop import Frame
from assistant.live.task import LiveTask
from assistant.nlu.normalize import basic_clean

log = logging.getLogger(__name__)

# Строго просьба повторить команду. Уточнения о цели и содержимом оставляем пользователю.
_REPEAT_SCREEN = re.compile(
    r"(?:пожалуйста |тогда |теперь |чтобы продолжить )*"
    r"(?:скажи(?:те)?|произнеси(?:те)?|повтори(?:те)?|спроси(?:те)?) "
    r"(?:пожалуйста |еще раз |команду |фразу )*"
    r"(?:что (?:сейчас )?на экране|посмотри на экран|опиши экран)"
)


@dataclass
class ScreenReply:
    """Проверка ответа до первой озвученной фразы или действия модели."""

    frame: Frame | None
    phrase: str
    requested: bool = False

    @cached_property
    def stale(self) -> bool:
        return bool(self.frame and self.frame.window_changed())

    def can_say(self, sentence: str) -> bool:
        if self.stale:
            return False
        # Подсказку в ответ на вопрос о самой команде нужно озвучить.
        if _REPEAT_SCREEN.fullmatch(basic_clean(sentence)) and not basic_clean(self.phrase).startswith(
            ("как ", "что сказать", "какой командой", "что нужно сказать")
        ):
            self.requested = True
            return False
        return True


class Refresh(BaseModel):
    """Модель может подождать загрузку, но не выбирает источник или область снимка."""

    model_config = ConfigDict(extra="forbid")
    wait_ms: int = Field(250, ge=0, le=2000, strict=True, description="Пауза перед чтением окна, мс")


def refresh_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "refresh_screen",
            "description": (
                "Ещё раз посмотреть на активное окно без нажатий. Используй, если окно ещё загружается "
                "или экран нужно обновить без действий. После действий экран обновляется сам."
            ),
            "parameters": Refresh.model_json_schema(),
        },
    }


def observe(
    screen: Screen,
    task: LiveTask,
    *,
    vision: bool,
    after_action: bool,
    allowed: Callable[[], bool],
    time_left: Callable[[], float],
) -> Frame | None:
    """Смена окна во время захвата обычна при запуске программы. Дать ему открыться."""
    retry = False
    while task.checkpoint(hands_off=after_action) and allowed() and time_left() > 0:
        revision = task.revision
        try:
            frame = Frame.read(screen, vision, text_fallback=retry)
        except Exception as exc:
            # В ошибках UI Automation встречаются заголовки окон и пользовательские данные.
            log.debug("Не удалось прочитать экран Live (%s)", type(exc).__name__)
            frame = None
        if not task.checkpoint(hands_off=after_action) or not allowed() or time_left() <= 0:
            return None
        if task.revision != revision:
            # При паузе, уточнении или вмешательстве старый кадр не уходит в модель.
            continue
        if retry or (frame and frame.available):
            return frame
        retry = True
        if not task.delay(0.12, time_left=time_left):
            break
    return None


def with_screen(message: dict[str, Any], frame: Frame | None) -> dict[str, Any]:
    """Дополняем копию последнего сообщения, сохраняя порядок запрос → действие → результат."""
    current = message.copy()
    if frame is None:
        current["content"] += "\n[Не удалось получить экран. Если он нужен, вызови refresh_screen.]"
        return current
    header = "Данные экрана"
    if message["role"] == "tool":
        header += " после действий. Используй только новые номера элементов и координаты"
    current["content"] += f"\n[{header}]\n{frame.report()}\n[Конец данных экрана]"
    if frame.jpeg:
        current["_image"] = base64.b64encode(frame.jpeg).decode("ascii")
    return current
