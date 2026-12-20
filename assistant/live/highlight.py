"""Подсказка на Windows. Рамка пропускает нажатия мыши и никогда не получает фокус."""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes
from typing import Any

from assistant.actions import winapi
from assistant.actions.screen import Rect, _per_monitor_dpi
from assistant.live.task import LiveTask

log = logging.getLogger(__name__)

# WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_TOPMOST
_FRAME_STYLE = 0x080800A8
_POPUP_DISABLED = 0x88000000
_SW_SHOWNOACTIVATE = 4


@contextmanager
def highlight(window: winapi.WindowInfo, rect: Rect, task: LiveTask) -> Iterator[None]:
    """Рамка живёт только до «Дальше», паузы, остановки или перехода к другому плану."""
    stop = threading.Event()

    def draw() -> None:
        try:
            _draw(window, rect, task, stop)
        except Exception:
            # Текстовые и голосовые подсказки работают и без визуального указателя.
            log.debug("Не удалось подсветить элемент окна", exc_info=True)

    thread = threading.Thread(target=draw, name="live-hint", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=0.4)


def _draw(window: winapi.WindowInfo, rect: Rect, task: LiveTask, stop: threading.Event) -> None:
    if rect.empty or rect.width > 16384 or rect.height > 16384:
        return
    _per_monitor_dpi()
    user, gdi = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    handle, num, integer = wintypes.HANDLE, wintypes.DWORD, ctypes.c_int

    def fn(dll: Any, name: str, result: Any, *args: Any) -> Any:
        proc = getattr(dll, name)
        proc.restype, proc.argtypes = result, args
        return proc

    create = fn(
        user,
        "CreateWindowExW",
        handle,
        num,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        num,
        integer,
        integer,
        integer,
        integer,
        handle,
        handle,
        handle,
        handle,
    )
    destroy = fn(user, "DestroyWindow", integer, handle)
    layer = fn(user, "SetLayeredWindowAttributes", integer, handle, num, wintypes.BYTE, num)
    client = fn(user, "GetDC", handle, handle)
    release = fn(user, "ReleaseDC", integer, handle, handle)
    paint = fn(user, "FillRect", integer, handle, ctypes.POINTER(wintypes.RECT), handle)
    brush = fn(gdi, "CreateSolidBrush", handle, num)
    delete = fn(gdi, "DeleteObject", integer, handle)
    region = fn(gdi, "CreateRoundRectRgn", handle, *([integer] * 6))
    combine = fn(gdi, "CombineRgn", integer, handle, handle, handle, integer)
    clip = fn(user, "SetWindowRgn", integer, handle, handle, integer)
    peek = fn(user, "PeekMessageW", integer, ctypes.POINTER(wintypes.MSG), handle, num, num, num)
    dispatch = fn(user, "DispatchMessageW", ctypes.c_ssize_t, ctypes.POINTER(wintypes.MSG))

    api = winapi.api()
    origin = wintypes.RECT()
    if not api.GetWindowRect(window.hwnd, ctypes.byref(origin)):
        return
    w, h = rect.width + 14, rect.height + 14
    hint = create(
        _FRAME_STYLE, "STATIC", "", _POPUP_DISABLED, rect.left - 7, rect.top - 7, w, h, None, None, None, None
    )
    if not hint:
        return
    cyan = brush(0xE2CF36)  # COLORREF — BGR
    outer = region(0, 0, w + 1, h + 1, 16, 16)
    inner = region(4, 4, w - 3, h - 3, 10, 10)
    try:
        if not (cyan and outer and inner and layer(hint, 0, 238, 2)):
            return
        if not combine(outer, outer, inner, 4) or not clip(hint, outer, 0):  # RGN_DIFF
            return
        outer = None  # После SetWindowRgn область принадлежит системе.
        msg, bounds = wintypes.MSG(), wintypes.RECT(0, 0, w, h)
        shown = False
        while not stop.is_set() and task.active:
            box = wintypes.RECT()
            visible = (
                task.snapshot()["phase"] == "guide"
                and api.GetForegroundWindow() == window.hwnd
                and winapi.window_pid(window.hwnd) == window.pid
                and api.GetWindowRect(window.hwnd, ctypes.byref(box))
                and bytes(box) == bytes(origin)
            )
            if visible != shown:
                api.ShowWindow(hint, _SW_SHOWNOACTIVATE if visible else 0)
                shown = visible
            while peek(ctypes.byref(msg), hint, 0, 0, 1):
                dispatch(ctypes.byref(msg))
            if shown:
                dc = client(hint)
                if dc:
                    try:
                        paint(dc, ctypes.byref(bounds), cyan)
                    finally:
                        release(hint, dc)
            stop.wait(0.08)
    finally:
        destroy(hint)
        for obj in (outer, inner, cyan):
            if obj:
                delete(obj)
