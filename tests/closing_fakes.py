"""Управляемые окна для проверки закрытия и Android без доступа к рабочему столу."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from assistant.actions import closing, winapi
from assistant.actions.screen import Element, Rect
from assistant.actions.winapi import WindowInfo


def question(
    body: str = "Сохранить изменения?", buttons: tuple[str, ...] = ("Сохранить", "Не сохранять", "Отмена")
) -> list[Element]:
    box = Rect(10, 10, 80, 45)
    return [Element("Text", body, box)] + [Element("Button", name, box) for name in buttons]


class FakeApps:
    """У каждого редактора по одному документу, на WM_CLOSE появляется свой новый диалог."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, count: int = 1) -> None:
        self.windows = {
            i: WindowInfo(i, f"Файл {i}.txt — Редактор", "Editor", i + 100, "Editor.exe")
            for i in range(1, count + 1)
        }
        self.popups: dict[int, int] = {}
        self.controls = {i + 1000: question() for i in self.windows}
        self.blocked: set[int] = set()
        self.closed: set[int] = set()
        self.requests: list[int] = []
        self.invocations: list[tuple[int, str]] = []
        self.read: list[int] = []
        self.before_invoke: Callable[[], None] = lambda: None
        self.api = SimpleNamespace(
            IsWindowVisible=lambda h: h not in self.closed,
            IsWindowEnabled=lambda h: h not in self.popups and h not in self.blocked,
            GetConsoleWindow=lambda: 900,
            GetWindow=self.get_window,
            PostMessageW=self.post,
        )
        self.winapi = SimpleNamespace(
            api=lambda: self.api,
            own_process_tree=lambda: {600, 601},
            list_windows=lambda: list(self.windows.values()),
            window_pid=lambda h: self.windows[self.owner(h)].pid,
            window_class=lambda h: self.windows[h].class_name if h in self.windows else "#32770",
            window_title=lambda h: self.windows[h].title if h in self.windows else "Редактор",
            GW_OWNER=winapi.GW_OWNER,
            GW_ENABLEDPOPUP=winapi.GW_ENABLEDPOPUP,
            SHELL_WINDOW_CLASSES=winapi.SHELL_WINDOW_CLASSES,
            WM_CLOSE=winapi.WM_CLOSE,
        )
        # Подменяем локальные ссылки только в модуле закрытия.
        monkeypatch.setattr(closing, "winapi", self.winapi)
        monkeypatch.setattr(closing, "WindowsDesktop", lambda timeout: self)

    def owner(self, hwnd: int) -> int:
        return next((w for w, popup in self.popups.items() if hwnd == popup), hwnd)

    def get_window(self, hwnd: int, code: int) -> int:
        if code == winapi.GW_OWNER:
            return self.owner(hwnd) if hwnd in self.popups.values() else 0
        assert code == winapi.GW_ENABLEDPOPUP
        return self.popups.get(hwnd, hwnd)

    def post(self, hwnd: int, message: int, wparam: int, lparam: int) -> bool:
        assert (message, wparam, lparam) == (winapi.WM_CLOSE, 0, 0)
        self.requests.append(hwnd)
        if hwnd + 1000 in self.controls:
            self.popups[hwnd] = hwnd + 1000
        else:
            self.closed.add(hwnd)
        return True

    def dialog_elements(self, hwnd: int) -> list[Element]:
        self.read.append(hwnd)
        return self.controls[hwnd]

    def invoke_dialog_button(self, hwnd: int, choose: Callable, valid: Callable) -> bool:
        button = choose(self.controls[hwnd])
        self.before_invoke()
        if not button or not valid():
            return False
        self.invocations.append((hwnd, button.name))
        self.closed.update([self.owner(hwnd), hwnd])
        return True
