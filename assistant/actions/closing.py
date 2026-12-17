"""Штатное закрытие окон и выбор для распознанных вопросов о сохранении."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from assistant.actions import winapi
from assistant.actions.registry import ActionError
from assistant.actions.screen import Element, WindowsDesktop
from assistant.actions.winapi import WindowInfo

# Запрашиваем решение только в потоке команды привязанного телефона. Обычные команды на
# ПК и старые версии Android оставляют любые вопросы в самих программах.
SaveChoice = Callable[[str, Callable[[], bool]], str]
_phone: ContextVar[tuple[SaveChoice | None, threading.Event] | None] = ContextVar(
    "phone_save_dialogs", default=None
)


@contextmanager
def phone_dialogs(choose: SaveChoice | None, cancelled: threading.Event) -> Iterator[None]:
    token = _phone.set((choose, cancelled))
    try:
        yield
    finally:
        _phone.reset(token)


# Проводник также обслуживает панель задач, рабочий стол и системные окна.
_PROTECTED = winapi.SHELL_PROCESSES | {
    "jarvis.exe",
    "jarvisconsole.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "searchhost.exe",
    "searchapp.exe",
    "textinputhost.exe",
    "lockapp.exe",
    "dwm.exe",
}


def _target(window: WindowInfo, own: set[int], console: int) -> bool:
    if (
        not window.hwnd
        or not window.pid
        or not window.process
        or not window.title
        or window.pid in own
        or window.hwnd == console
        or window.class_name in winapi.SHELL_WINDOW_CLASSES
        or window.class_name == "#32770"
    ):
        return False
    process = window.process.casefold()
    if process == "explorer.exe":
        return window.class_name in ("CabinetWClass", "ExploreWClass")
    return process not in _PROTECTED


def _present(window: WindowInfo) -> bool:
    return (
        winapi.api().IsWindowVisible(window.hwnd)
        and winapi.window_pid(window.hwnd) == window.pid
        and winapi.window_class(window.hwnd) == window.class_name
    )


def _popup(window: WindowInfo) -> int:
    """Только видимый, активный диалог, непосредственно принадлежащий этому окну и процессу."""
    user = winapi.api()
    hwnd = user.GetWindow(window.hwnd, winapi.GW_ENABLEDPOPUP)
    if (
        hwnd
        and hwnd != window.hwnd
        and user.IsWindowVisible(hwnd)
        and user.IsWindowEnabled(hwnd)
        and user.GetWindow(hwnd, winapi.GW_OWNER) == window.hwnd
        and winapi.window_pid(hwnd) == window.pid
    ):
        return hwnd
    return 0


def _label(name: str) -> str:
    return " ".join(name.casefold().replace("&", "").replace("’", "'").split())


# Для кнопок «Да»/«Нет» проверяем и направление самого вопроса. В частности, «Отменить
# изменения?» и «Закрыть без сохранения?» означают противоположное.
_SAVE_QUESTION = re.compile(
    r"^(?:(?:вы )?хотите )?сохранить (?:изменения|файл|документ)\b"
    r"|^(?:do you want to save\b|save changes\b)"
)
_BUTTONS = (
    ("сохранить", "не сохранять", "отмена"),
    ("save", "don't save", "cancel"),
    ("save", "do not save", "cancel"),
    ("да", "нет", "отмена"),
    ("yes", "no", "cancel"),
)


@dataclass(frozen=True)
class _Prompt:
    owner_title: str
    caption: str
    body: str
    save: str
    discard: str
    # Вопрос длиннее экранной подписи или два похожих файла не должны получить чужой ответ.
    controls: tuple[tuple[str, str, bool], ...]

    @property
    def question(self) -> str:
        title = " ".join(self.owner_title.split())
        return f"{title}\n\n{self.body or 'Сохранить изменения?'}"


def _recognize(owner_title: str, caption: str, elements: list[Element]) -> _Prompt | None:
    if not owner_title.strip() or _label(caption).startswith(("сохранить как", "save as")):
        return None
    labels = []
    texts = []
    for element in elements:
        if element.kind == "Button":
            label = _label(element.name)
            if label in ("закрыть", "close"):  # крестик заголовка Windows
                continue
            if not element.enabled or element.rect.empty:
                return None
            labels.append(label)
        elif element.kind == "Text":
            texts.append(element.name)
        elif element.kind not in ("TitleBar", "MenuBar", "MenuItem", "Pane", "Image", "Group", "Separator"):
            # Редактор имени, выбор папки, флажок «для всех», дополнительные варианты и т. п.
            return None
    body = " ".join(" ".join(texts).split())
    if len(body) + len(owner_title) > 2000 or len(labels) != 3:
        return None
    for save, discard, cancel in _BUTTONS:
        if set(labels) != {save, discard, cancel}:
            continue
        if save in ("да", "yes") and not (_SAVE_QUESTION.match(_label(body)) and "?" in body):
            return None
        controls = tuple((e.kind, e.name, e.enabled) for e in elements)
        return _Prompt(owner_title, caption, body, save, discard, controls)
    return None


def _respond(
    ui: WindowsDesktop, window: WindowInfo, popup: int, choose: SaveChoice, cancelled: threading.Event
) -> bool:
    """Сверяем владельца, текст, кнопки и отмену после ответа. Ничего не нажимаем при сомнении."""
    title = winapi.window_title(window.hwnd)
    caption = winapi.window_title(popup)
    dialog_class = winapi.window_class(popup)

    def valid() -> bool:
        return (
            not cancelled.is_set()
            and _present(window)
            and not winapi.api().IsWindowEnabled(window.hwnd)
            and _popup(window) == popup
            and winapi.window_class(popup) == dialog_class
            and winapi.window_title(window.hwnd) == title
            and winapi.window_title(popup) == caption
        )

    if not valid():
        return False
    elements = ui.dialog_elements(popup)
    if not any(e.kind == "Button" for e in elements):
        # Некоторые редакторы показывают окно до создания кнопок.
        if cancelled.wait(0.15) or not valid():
            return False
        elements = ui.dialog_elements(popup)
    prompt = _recognize(title, caption, elements)
    if prompt is None or not valid():
        return False
    choice = choose(prompt.question, valid)
    if choice not in ("save", "discard") or not valid():
        return False

    def button(elements: list[Element]) -> Element | None:
        if _recognize(title, caption, elements) != prompt:
            return None
        label = prompt.save if choice == "save" else prompt.discard
        return next(e for e in elements if e.kind == "Button" and _label(e.name) == label)

    return ui.invoke_dialog_button(popup, button, valid)


def close_all_apps() -> str:
    """Один WM_CLOSE на каждое обычное окно из исходного списка. Никогда не завершаем процессы."""
    user = winapi.api()
    own = winapi.own_process_tree()
    console = user.GetConsoleWindow() or 0
    choose, cancelled = _phone.get() or (None, threading.Event())
    windows = {w.hwnd: w for w in winapi.list_windows() if _target(w, own, console)}
    if not windows:
        return "Нет открытых программ для закрытия"

    pending: dict[int, WindowInfo] = {}
    seen: set[int] = set()
    for hwnd, window in windows.items():
        if cancelled.is_set():
            return "Закрытие остановлено"
        if not (
            _present(window)
            and user.IsWindowEnabled(hwnd)
            and not user.GetWindow(hwnd, winapi.GW_OWNER)
            and winapi.window_title(hwnd) == window.title
        ):
            continue
        # Не отвечаем на диалоги, которые уже были открыты до команды.
        if popup := _popup(window):
            seen.add(popup)
        if user.PostMessageW(hwnd, winapi.WM_CLOSE, 0, 0):
            pending[hwnd] = window

    _wait_for_windows(pending, choose, cancelled, seen)
    remaining = sum(bool(_present(w)) for w in windows.values())
    if cancelled.is_set():
        return "Закрытие остановлено"
    if remaining == 1:
        return "Одно окно осталось открытым. Проверьте его на компьютере."
    if remaining:
        return f"На ПК осталось открытых окон — {remaining}. Проверьте их на компьютере."
    return "Все окна программ закрыты. Я остаюсь на связи."


def _wait_for_windows(
    pending: dict[int, WindowInfo], choose: SaveChoice | None, cancelled: threading.Event, seen: set[int]
) -> None:
    # Ждём все программы вместе. Каждому документу нужен свой явный ответ.
    ui = WindowsDesktop(timeout=2.5)
    deadline = time.monotonic() + 2.0
    while pending and not cancelled.is_set() and time.monotonic() < deadline:
        for hwnd, window in list(pending.items()):
            if cancelled.is_set():
                return
            if not _present(window):
                del pending[hwnd]
                continue
            if winapi.api().IsWindowEnabled(hwnd):
                continue
            if choose is None:
                del pending[hwnd]
                continue
            popup = _popup(window)
            if not popup or popup in seen:
                continue
            seen.add(popup)
            try:
                acted = _respond(ui, window, popup, choose, cancelled)
            except (ActionError, OSError):
                # Недоступное или исчезнувшее окно, ошибка UI Automation — оставляем выбор на ПК.
                acted = False
            if not acted:
                del pending[hwnd]
            deadline = time.monotonic() + 2.0
        if pending:
            cancelled.wait(0.08)
