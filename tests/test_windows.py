"""Проверки на настоящей Windows (в CI — на раннере GitHub Actions).

Тесты с меткой desktop создают собственные окна, печатают в них через SendInput и
закрывают Блокнот. Чтобы не мешать работе за компьютером, они запускаются только
при JARVIS_DESKTOP_TESTS=1 (так сделано в CI). Если интерактивного рабочего стола нет
(окно не получает фокус), они пропускаются.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from ctypes import wintypes
from pathlib import Path
from typing import Any

import pytest

pytestmark = [
    pytest.mark.windows,
    pytest.mark.skipif(sys.platform != "win32", reason="нужна Windows"),
]

if sys.platform == "win32":
    from assistant.actions import closing, winapi
    from assistant.actions.apps import AppIndex, scan_installed_apps
    from assistant.actions.input import press_hotkey, text_events, type_unicode
    from assistant.actions.registry import ActionError, ActionRegistry
    from assistant.actions.screen import Screen, WindowsDesktop
    from assistant.actions.volume import VolumeController
    from assistant.config import AppsConfig

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = (
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    )  # fmt: skip
    user32.DestroyWindow.argtypes = (wintypes.HWND,)
    user32.SetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPCWSTR)
    user32.EnableWindow.argtypes = (wintypes.HWND, wintypes.BOOL)
    user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.IsWindow.argtypes = (wintypes.HWND,)
    user32.IsZoomed.argtypes = (wintypes.HWND,)
    user32.IsIconic.argtypes = (wintypes.HWND,)
    user32.PeekMessageW.argtypes = (
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    )
    user32.MsgWaitForMultipleObjectsEx.argtypes = (
        wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    )
    user32.MsgWaitForMultipleObjectsEx.restype = wintypes.DWORD
    user32.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
    user32.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSW(ctypes.Structure):
        _fields_ = (
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        )

    user32.DefWindowProcW.restype = LRESULT
    user32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    user32.RegisterClassW.restype = wintypes.ATOM
    user32.RegisterClassW.argtypes = (ctypes.POINTER(WNDCLASSW),)
    user32.UnregisterClassW.argtypes = (wintypes.LPCWSTR, wintypes.HINSTANCE)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
    user32.SendMessageW.restype = LRESULT
    user32.SendMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

WS_OVERLAPPEDWINDOW = 0x00CF0000
WS_VISIBLE = 0x10000000
WS_CHILD = 0x40000000
ES_AUTOHSCROLL = 0x0080
BS_AUTOCHECKBOX = 0x0003
BM_GETCHECK = 0x00F0
WM_COMMAND = 0x0111
PM_REMOVE = 0x0001


def pump(seconds: float = 0.4, *, events: bool = False) -> None:
    """Обрабатывает сообщения окон этого потока (ввод с клавиатуры приходит сюда)."""
    msg = wintypes.MSG()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        if events:
            # Как обычное окно Windows, сразу отвечаем на синхронные запросы UI Automation.
            timeout = max(0, int((deadline - time.monotonic()) * 1000))
            # QS_ALLINPUT, MWMO_INPUTAVAILABLE. Запросы к окну приходят также через SendMessage.
            user32.MsgWaitForMultipleObjectsEx(0, None, timeout, 0x04FF, 0x0004)
        else:
            time.sleep(0.01)


def create_window(class_name: str, title: str, style: int = 0) -> int:
    hwnd = user32.CreateWindowExW(
        0, class_name, title, WS_OVERLAPPEDWINDOW | WS_VISIBLE | style, 200, 200, 640, 160,
        None, None, None, None,
    )  # fmt: skip
    assert hwnd, f"CreateWindowExW: ошибка {ctypes.get_last_error()}"
    pump(0.2)
    return hwnd


def activate_or_skip(hwnd: int) -> None:
    if not winapi.activate_window(hwnd):
        pytest.skip("Нет интерактивного рабочего стола: окно не получает фокус")
    pump(0.2)


def wait_for_keyboard_hook(timeout: float = 5.0) -> None:
    """Ждёт, пока библиотека keyboard поставит перехват клавиатуры.

    add_hotkey возвращается сразу, а перехват (SetWindowsHookEx) ставится в отдельном
    потоке: нажатия, отправленные раньше, до библиотеки не доходят. Поэтому нажимаем
    F24 (такой клавиши на клавиатурах нет), пока библиотека её не увидит.
    """
    import keyboard

    seen = threading.Event()
    remove = keyboard.hook(lambda event: seen.set())
    try:
        deadline = time.monotonic() + timeout
        while not seen.is_set() and time.monotonic() < deadline:
            press_hotkey("f24")
            seen.wait(0.1)
    finally:
        remove()
    assert seen.is_set(), "перехват клавиатуры библиотекой keyboard не включился"


@pytest.fixture
def edit_window() -> Iterator[int]:
    """Окно-поле ввода (стандартный класс EDIT), активное и пустое."""
    hwnd = create_window("EDIT", "", ES_AUTOHSCROLL)
    try:
        activate_or_skip(hwnd)
        yield hwnd
    finally:
        user32.DestroyWindow(hwnd)
        pump(0.1)


def test_input_struct_has_native_size() -> None:
    assert ctypes.sizeof(winapi.INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


def test_window_queries_work() -> None:
    windows = winapi.list_windows()
    assert isinstance(windows, list)
    assert all(w.title for w in windows)
    assert isinstance(winapi.foreground_window(), winapi.WindowInfo)
    assert winapi.own_process_tree()


def test_text_events_use_unicode_and_surrogates() -> None:
    events = text_events("Ё😀\n")
    assert len(events) == 2 + 4 + 2  # Ё — одна единица UTF-16, эмодзи — две, Enter
    assert events[0].ki.dwFlags & winapi.KEYEVENTF_UNICODE and events[0].ki.wScan == ord("Ё")
    assert events[-1].ki.wVk == 0x0D


def test_key_events_have_scan_codes_and_extended_flag() -> None:
    letter = winapi.key_event(ord("A"), up=False)
    assert letter.ki.wScan != 0 and not letter.ki.dwFlags & winapi.KEYEVENTF_EXTENDEDKEY
    arrow = winapi.key_event(0x25, up=True)
    assert arrow.ki.dwFlags & winapi.KEYEVENTF_EXTENDEDKEY and arrow.ki.dwFlags & winapi.KEYEVENTF_KEYUP


def test_powershell_output_keeps_cyrillic(registry: ActionRegistry, tmp_path: Path) -> None:
    from assistant.actions.executor import StepStatus
    from tests.test_executor import make_executor

    executor, confirmer, _ = make_executor(registry, tmp_path, answer=False)
    steps = executor.plan([("run_shell", {"command": "Write-Output 'Привет, мир'"})])
    result = executor.run(steps, source="llm")
    assert result.ok and result.last_text == "Привет, мир" and not confirmer.questions
    executor.policy.confirm_powershell = True
    assert executor.run(steps, source="llm").status is StepStatus.CANCELLED
    assert len(confirmer.questions) == 1


def test_known_folders_exist() -> None:
    from assistant.actions.files import known_folder

    for key in ("desktop", "documents", "downloads"):
        assert known_folder(key).is_dir(), key


def test_single_instance_and_show_request() -> None:
    from assistant.instance import SingleInstance

    name = f"JarvisTest-{os.getpid()}"  # не мешает запущенному ассистенту
    first = SingleInstance(name)
    shown = threading.Event()
    assert first.acquire()
    first.listen(shown.set)
    results: dict[str, bool] = {}

    def second_launch() -> None:
        # Мьютекс принадлежит потоку: другой поток — как другой процесс.
        second = SingleInstance(name)
        results["acquired"] = second.acquire()
        results["notified"] = second.notify()

    thread = threading.Thread(target=second_launch)
    thread.start()
    thread.join(5)
    assert results == {"acquired": False, "notified": True}
    assert shown.wait(3), "первый экземпляр не получил просьбу показать окно"
    first.release()

    def after_restart() -> None:
        later = SingleInstance(name)
        results["after"] = later.acquire(wait=1.0)
        later.release()

    thread = threading.Thread(target=after_restart)
    thread.start()
    thread.join(5)
    assert results["after"]


def test_autostart_shortcut_round_trip(tmp_path: Path) -> None:
    from assistant.autostart import Autostart, in_com_thread, launch_command, read_shortcut

    config = tmp_path / "config.yaml"
    autostart = Autostart(config, folder=tmp_path / "Startup")
    autostart.set(True)
    assert autostart.enabled()
    program, arguments, workdir = in_com_thread(lambda: read_shortcut(autostart.path))
    expected = launch_command(config)
    assert (Path(program), arguments, Path(workdir)) == expected
    autostart.set(False)
    assert not autostart.enabled()


def test_installed_apps_are_found() -> None:
    entries = scan_installed_apps()
    assert entries, "в меню «Пуск» не нашлось ни одного приложения"
    index = AppIndex(AppsConfig(), scanner=lambda: entries)
    index.refresh()
    found = index.find("powershell")
    assert found is not None and "powershell" in found.name.lower()


def test_app_list_keeps_russian_names_without_console(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Jarvis.exe — окно без консоли: PowerShell, запущенный из него, пишет не в UTF-8, и русские
    # названия программ (и папки вроде C:\\Users\\Александр) приходили искажёнными. Список программ
    # теперь приходит как JSON в base64. Проверяется из pythonw — тоже процесса без консоли.
    import json

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pytest.skip("нет pythonw.exe")
    result = tmp_path / "result.json"
    code = f"""
import json, subprocess
from assistant.actions.apps import powershell_json
new = powershell_json("@{{ name = 'Яндекс Музыка'; programs = [Environment]::GetFolderPath('Programs') }}")
old = subprocess.run(
    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
     "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Write-Output 'Яндекс Музыка'"],
    capture_output=True, creationflags=0x08000000,
).stdout.decode("utf-8-sig", errors="replace").strip()
open(r"{result}", "w", encoding="utf-8").write(json.dumps({{"new": new, "old": old}}))
"""
    subprocess.run(
        [str(pythonw), "-c", code], timeout=120, check=True, cwd=Path(__file__).resolve().parents[1]
    )
    data = json.loads(result.read_text(encoding="utf-8"))
    with capsys.disabled():
        print(f"\nПрежний способ из процесса без консоли: {data['old']!r}")
    assert data["new"]["name"] == "Яндекс Музыка"
    assert Path(data["new"]["programs"]).is_dir()


def test_volume_controller_round_trip() -> None:
    controller = VolumeController()
    try:
        before = controller.get()
    except ActionError:
        pytest.skip("Нет устройства вывода звука")
    try:
        assert 0 <= before <= 100
        assert controller.set(before) == before
        assert controller.get() == before
    finally:
        controller.set(before)


@pytest.mark.desktop
@pytest.mark.skipif(
    os.environ.get("JARVIS_DESKTOP_TESTS") != "1", reason="включаются через JARVIS_DESKTOP_TESTS=1"
)
class TestDesktop:
    def test_types_cyrillic_and_punctuation(self, edit_window: int) -> None:
        type_unicode("Привет, мир! Ёж 123 — test")
        pump()
        assert winapi.window_title(edit_window) == "Привет, мир! Ёж 123 — test"

    def test_types_emoji(self, edit_window: int) -> None:
        type_unicode("ok 😀")
        pump()
        assert winapi.window_title(edit_window) == "ok 😀"

    def test_hotkeys_and_extended_keys(self, edit_window: int) -> None:
        type_unicode("ac")
        press_hotkey("left")
        type_unicode("b")
        press_hotkey("home")
        type_unicode("_")
        pump()
        assert winapi.window_title(edit_window) == "_abc"
        press_hotkey("backspace")
        press_hotkey("end")
        type_unicode("!")
        pump()
        assert winapi.window_title(edit_window) == "abc!"

    def test_window_actions(self, edit_window: int, registry: ActionRegistry) -> None:
        action = registry.get("window_action")
        action.run(action.parse_args({"action": "maximize"}))
        pump()
        assert user32.IsZoomed(edit_window)
        action.run(action.parse_args({"action": "restore"}))
        pump()
        assert not user32.IsZoomed(edit_window)
        with pytest.raises(ActionError, match="самого ассистента"):
            action.run(action.parse_args({"action": "close"}))
        action.run(action.parse_args({"action": "minimize"}))
        pump()
        assert user32.IsIconic(edit_window)

    def test_focus_window_by_title(self, registry: ActionRegistry) -> None:
        alpha = create_window("STATIC", "JarvisTestAlpha")
        bravo = create_window("STATIC", "JarvisTestBravo")
        try:
            activate_or_skip(alpha)
            action = registry.get("focus_window")
            assert "JarvisTestBravo" in action.run(action.parse_args({"title": "JarvisTestBravo"}))
            pump()
            assert winapi.api().GetForegroundWindow() == bravo
        finally:
            user32.DestroyWindow(alpha)
            user32.DestroyWindow(bravo)
            pump(0.1)

    def test_global_hotkeys(self) -> None:
        from assistant.actions.input import parse_hotkey
        from assistant.hotkeys import HotkeyManager

        manager = HotkeyManager()
        pressed, down, up = threading.Event(), threading.Event(), threading.Event()
        try:
            manager.add_press("ctrl+alt+f9", pressed.set)
            manager.add_hold("ctrl+alt+f10", down.set, up.set)
            wait_for_keyboard_hook()
            # Клавиши держим, пока библиотека не увидит нажатие. Её поток обработки сверяет
            # сочетание с клавишами, нажатыми в момент обработки (keyboard/__init__.py,
            # pre_process_event), а SendInput отпускает их раньше, чем он успевает. Человек
            # держит клавиши десятки миллисекунд, поэтому в программе этой гонки нет.
            codes = parse_hotkey("ctrl+alt+f9")
            winapi.send_inputs([winapi.key_event(vk, up=False) for vk in codes])
            try:
                assert pressed.wait(3), "нажатие ctrl+alt+f9 не дошло"
            finally:
                winapi.send_inputs([winapi.key_event(vk, up=True) for vk in reversed(codes)])
            codes = parse_hotkey("ctrl+alt+f10")
            winapi.send_inputs([winapi.key_event(vk, up=False) for vk in codes])
            assert down.wait(3), "удержание ctrl+alt+f10 не началось"
            assert not up.is_set()
            winapi.send_inputs([winapi.key_event(vk, up=True) for vk in reversed(codes)])
            assert up.wait(3), "отпускание ctrl+alt+f10 не дошло"
        finally:
            manager.close()

    def test_clipboard_round_trip(self, registry: ActionRegistry) -> None:
        put, get = registry.get("clipboard_set"), registry.get("clipboard_get")
        put.run(put.parse_args({"text": "Проверка буфера 😀"}))
        assert get.run(get.parse_args({})) == "Проверка буфера 😀"

    def test_mouse_click_moves_cursor(self, edit_window: int, registry: ActionRegistry) -> None:
        rect = wintypes.RECT()
        user32.GetWindowRect(edit_window, ctypes.byref(rect))
        x, y = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
        action = registry.get("mouse_click")
        action.run(action.parse_args({"x": x, "y": y}))
        pump(0.1)
        assert winapi.cursor_position() == (x, y)

    def test_close_app_closes_notepad(self, registry: ActionRegistry) -> None:
        process = subprocess.Popen(["notepad.exe"])
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if any(w.process.lower() == "notepad.exe" for w in winapi.list_windows()):
                    break
                time.sleep(0.2)
            else:
                pytest.skip("Окно Блокнота не появилось")
            action = registry.get("close_app")
            action.run(action.parse_args({"name": "notepad"}))
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(
                w.process.lower() == "notepad.exe" for w in winapi.list_windows()
            ):
                time.sleep(0.2)
            assert not any(w.process.lower() == "notepad.exe" for w in winapi.list_windows())
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)


class Form:
    """Окно с настоящими кнопками Windows; нажатия (WM_COMMAND от кнопок) записываются.

    У каждого окна свой класс: процедура окна — метод этого объекта, и класс, оставшийся от
    прошлого теста, вызывал бы процедуру уже удалённого объекта.
    """

    SAVE, CANCEL, REMEMBER, DISCARD = 101, 102, 103, 104

    def __init__(self, owner: int | None = None) -> None:
        self.clicked: list[int] = []
        self.on_click: Callable[[int], None] | None = None
        # Ссылка на процедуру окна держится, пока окно живо: иначе её соберёт сборщик мусора.
        self._proc = WNDPROC(self._window_proc)
        self.instance = kernel32.GetModuleHandleW(None)
        self.class_name = f"JarvisScreenTest{id(self)}"
        window_class = WNDCLASSW(
            lpfnWndProc=self._proc, hInstance=self.instance, lpszClassName=self.class_name
        )
        window_class.hbrBackground = 6  # COLOR_WINDOW + 1
        assert user32.RegisterClassW(ctypes.byref(window_class)), f"RegisterClassW: {ctypes.get_last_error()}"
        self.hwnd = user32.CreateWindowExW(
            0, self.class_name, "Проверка экрана", (0x80000000 if owner else WS_OVERLAPPEDWINDOW),
            200, 200, 640, 260, owner, None, self.instance, None,
        )  # fmt: skip
        assert self.hwnd, f"CreateWindowExW: ошибка {ctypes.get_last_error()}"
        self.save = self._control("BUTTON", "Сохранить", 0, 20, 20, self.SAVE)
        self.cancel = self._control("BUTTON", "Отмена", 0, 160, 20, self.CANCEL)
        if owner:
            self._control("BUTTON", "Не сохранять", 0, 300, 20, self.DISCARD)
            self._control("STATIC", "Сохранить изменения?", 0, 20, 80, 105)
        else:
            self.remember = self._control("BUTTON", "Запомнить меня", BS_AUTOCHECKBOX, 20, 80, self.REMEMBER)
        winapi.api().ShowWindow(self.hwnd, 5)
        pump(0.2)

    def _control(self, kind: str, text: str, style: int, x: int, y: int, control_id: int) -> int:
        hwnd = user32.CreateWindowExW(
            0, kind, text, WS_CHILD | WS_VISIBLE | style, x, y, 130, 32, self.hwnd, control_id, self.instance,
            None,
        )  # fmt: skip
        assert hwnd, f"CreateWindowExW({text}): ошибка {ctypes.get_last_error()}"
        return hwnd

    def _window_proc(self, hwnd: int, message: int, wparam: int, lparam: int) -> int:
        if message == WM_COMMAND and lparam:
            self.clicked.append(wparam & 0xFFFF)
            if self.on_click:
                self.on_click(wparam & 0xFFFF)
        return user32.DefWindowProcW(hwnd, message, wparam, lparam)

    def checked(self) -> bool:
        return user32.SendMessageW(self.remember, BM_GETCHECK, 0, 0) == 1

    def close(self) -> None:
        user32.DestroyWindow(self.hwnd)
        pump(0.1)
        user32.UnregisterClassW(self.class_name, self.instance)


def while_pumping[T](work: Callable[[], T], timeout: float = 30, *, events: bool = False) -> T:
    """Выполняет work в другом потоке, а этот обрабатывает сообщения окон.

    UI Automation спрашивает окна теста сообщениями: если поток окна ждёт, ответ не придёт.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = work()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while thread.is_alive() and time.monotonic() < deadline:
        pump(0.05, events=events)
    assert not thread.is_alive(), "действие не закончилось"
    if "error" in box:
        raise box["error"]
    return box["value"]


@pytest.fixture
def form() -> Iterator[Form]:
    window = Form()
    try:
        activate_or_skip(window.hwnd)
        yield window
    finally:
        window.close()


@pytest.mark.skipif(
    os.environ.get("JARVIS_DESKTOP_TESTS") != "1", reason="включаются через JARVIS_DESKTOP_TESTS=1"
)
class TestScreen:
    """describe_screen, click_ui_element и click_screen на окне с настоящими кнопками."""

    def test_live_guide_ring_never_takes_focus_or_clicks(
        self, form: Form, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from assistant.actions.screen import Rect
        from assistant.live.highlight import highlight
        from assistant.live.task import LiveTask, Mode

        api = winapi.api()
        show = api.ShowWindow
        hints: list[int] = []

        def observe(hwnd: int, mode: int) -> int:
            result = show(hwnd, mode)
            if mode and winapi.window_class(hwnd).lower() == "static":
                hints.append(hwnd)
            return result

        def wait(predicate: Callable[[], bool]) -> None:
            deadline = time.monotonic() + 4
            while not predicate() and time.monotonic() < deadline:
                pump(0.03)
            assert predicate()

        monkeypatch.setattr(api, "ShowWindow", observe)
        box = wintypes.RECT()
        assert api.GetWindowRect(form.save, ctypes.byref(box))
        rect = Rect(box.left, box.top, box.right, box.bottom)
        task = LiveTask(Mode.GUIDE, "guide", threading.Event(), print, lambda: None)
        task.present(["Нажмите «Сохранить»"])
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            highlight(winapi.window_info(form.hwnd), rect, task),
        ):
            step = pool.submit(task.step, 1)
            try:
                wait(lambda: bool(hints and api.IsWindowVisible(hints[0])))
                assert api.GetForegroundWindow() == form.hwnd
                assert not api.IsWindowEnabled(hints[0])
                point = wintypes.POINT(*rect.center)
                assert api.GetAncestor(api.WindowFromPoint(point), 2) == form.hwnd
                assert task.control("pause")
                wait(lambda: not api.IsWindowVisible(hints[0]))
                assert task.control("resume")
                wait(lambda: bool(api.IsWindowVisible(hints[0])))
                assert task.control("next", index=1)
                assert step.result(3)
            finally:
                task.control("stop")
        wait(lambda: not user32.IsWindow(hints[0]))
        assert not form.clicked and api.GetForegroundWindow() == form.hwnd

    def test_live_point_input_checks_coordinates_before_click(self, form: Form) -> None:
        from assistant.live.desktop import Frame

        desktop = WindowsDesktop(skip_own=False)
        frame = while_pumping(lambda: Frame.read(Screen(desktop), vision=False))
        target = next(e for e in frame.visible if e.name == "Отмена")
        assert frame.window.hwnd == form.hwnd
        # Даже с правильным фокусом точка за границами формы недоступна.
        with pytest.raises(ActionError, match="вне окна"):
            while_pumping(lambda: desktop.point_input(form.hwnd, (-1, -1), frame.guard))
        assert not form.clicked
        while_pumping(lambda: desktop.point_input(form.hwnd, target.rect.center, frame.guard))
        pump(0.3)
        assert form.clicked == [Form.CANCEL]

    @pytest.mark.parametrize("by_point", [False, True])
    def test_live_plan_checks_native_buttons_and_focus(
        self, form: Form, registry: ActionRegistry, by_point: bool,
    ) -> None:
        import json
        from unittest.mock import Mock

        from assistant.actions.executor import ActionExecutor, StepStatus
        from assistant.live.desktop import Frame
        from assistant.live.runner import run_plan
        from assistant.live.task import LiveTask, Mode
        from assistant.safety.confirm import StaticConfirmer
        from assistant.safety.policy import SafetyPolicy

        screen = Screen(WindowsDesktop(skip_own=False))
        frame = while_pumping(lambda: Frame.read(screen, vision=True))
        assert frame.window.hwnd == form.hwnd and frame.jpeg and frame.shot
        assert winapi.last_input_tick() is not None
        index = {e.name: i for i, e in enumerate(frame.visible, 1)}
        first = {
            "kind": "click", "title": "Сохранить", "element": index["Сохранить"],
            "label": "Сохранить", "expect": {"kind": "none"},
        }
        if by_point:
            save = frame.visible[index["Сохранить"] - 1]
            first = {
                "kind": "click", "title": "Сохранить", "at": list(frame.shot.to_shot(*save.rect.center)),
                "expect": {"kind": "none"},
            }
        second = {
            "kind": "click", "title": "Отметить", "element": index["Запомнить меня"],
            "label": "Запомнить меня", "expect": {"kind": "screen_change"},
        }
        payload = json.dumps({"app": frame.window.process, "steps": [first, second]})
        ask = StaticConfirmer(True)
        executor = ActionExecutor(registry, SafetyPolicy(), ask, Mock())
        task = LiveTask(Mode.ACT, "window", threading.Event(), print, lambda: None, input_tick=lambda: None)

        def execute() -> Any:
            return run_plan(payload, frame=frame, executor=executor, task=task,
                            phrase="Проверь окно", confirmer=ask, time_left=lambda: 60)

        result = while_pumping(execute)
        pump(0.2)
        assert result.status == StepStatus.DONE, result.text
        assert form.clicked == [Form.SAVE, Form.REMEMBER] and form.checked()
        assert task.index == 2 and not ask.questions

        # Вторая программа в фокусе между запросом к модели и ответом. Не возвращать фокус
        # автоматически, даже если окна теста принадлежат одному процессу.
        other = Form()
        try:
            activate_or_skip(other.hwnd)
            assert while_pumping(execute).status == StepStatus.FAILED
            assert not other.clicked and len(form.clicked) == 2
        finally:
            other.close()

    @pytest.mark.parametrize("access", ["ask", "month", "full"])
    def test_live_permissions_on_native_buttons(
        self, form: Form, registry: ActionRegistry, capfd: pytest.CaptureFixture[str], access: str
    ) -> None:
        """Только кнопки тестового окна Win32. Реальные действия видны по подписи в окне."""
        import json
        from unittest.mock import Mock

        from assistant.actions.executor import ActionExecutor, StepStatus
        from assistant.live.access import LiveAccess
        from assistant.live.desktop import Frame
        from assistant.live.runner import run_plan
        from assistant.live.task import LiveTask, Mode
        from assistant.safety.confirm import StaticConfirmer
        from assistant.safety.policy import SafetyPolicy

        # Варианты создают окна в одних координатах. Если курсор остался над
        # «Отправить», после «Поиска» пропадёт подсветка наведения и проверка
        # снимка правильно остановит ввод. Начинаем с пустого места на форме.
        rect = wintypes.RECT()
        assert user32.GetWindowRect(form.hwnd, ctypes.byref(rect))
        assert winapi.api().SetCursorPos(rect.left + 50, rect.bottom - 45)
        search, send, restart = 106, 107, 108
        form._control("BUTTON", "Поиск", 0, 160, 80, search)
        form._control("BUTTON", "Отправить", 0, 300, 80, send)
        form._control("BUTTON", "Перезагрузка", 0, 440, 80, restart)
        pump(0.2)
        screen = Screen(WindowsDesktop(skip_own=False))
        frame = while_pumping(lambda: Frame.read(screen, vision=True))
        assert frame.window.hwnd == form.hwnd and frame.shot
        points = {e.name: frame.shot.to_shot(*e.rect.center) for e in frame.visible}
        steps = [
            {"kind": "click", "title": title, "at": points[button], "expect": {"kind": "none"}}
            for title, button in (
                ("Открыть поиск", "Поиск"), ("Далее", "Отправить"), ("Далее", "Перезагрузка")
            )
        ]
        ask = StaticConfirmer(False)
        policy = SafetyPolicy(live_access=LiveAccess().select(access))
        executor = ActionExecutor(registry, policy, ask, Mock())
        task = LiveTask(Mode.ACT, "chat", threading.Event(), print, lambda: None, input_tick=lambda: None)
        result = while_pumping(
            lambda: run_plan(
                json.dumps({"app": frame.window.process, "steps": steps}),
                frame=frame,
                executor=executor,
                task=task,
                phrase="Найди чат и отправь сообщение",
                confirmer=ask,
                time_left=lambda: 60,
            )
        )
        pump(0.2)
        assert result.status == StepStatus.CANCELLED, result.text
        assert form.clicked == ([search] if access == "ask" else [search, send])
        button = "Отправить" if access == "ask" else "Перезагрузка"
        assert len(ask.questions) == 1 and button in ask.questions[0]
        if os.environ.get("GITHUB_ACTIONS"):
            with capfd.disabled():
                print(
                    f"\n::notice title=Live / Windows ({access})::Единственный вопрос перед «{button}». "
                    "После отказа нажатия нет.",
                    flush=True,
                )

    def test_live_autonomous_screen_on_windows(
        self, form: Form, registry: ActionRegistry, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Модель имитирована, оба плана и повторный запрос видят реальное окно Win32."""
        from unittest.mock import Mock

        from assistant.actions.executor import ActionExecutor
        from assistant.config import LlmConfig
        from assistant.live.desktop import Frame
        from assistant.live.task import LiveTask, Mode
        from assistant.llm.agent import Agent
        from assistant.llm.client import LlmClient
        from assistant.safety.confirm import StaticConfirmer
        from assistant.safety.policy import SafetyPolicy
        from tests.conftest import RecordingSpeaker
        from tests.llm_fakes import FakeOpenAI, factory_for, text_reply, tool_reply
        from tests.test_live_plan import step

        screen = Screen(WindowsDesktop(skip_own=False))
        frame = while_pumping(lambda: Frame.read(screen, vision=False))
        assert frame.window.hwnd == form.hwnd
        index = {e.name: i for i, e in enumerate(frame.visible, 1)}
        check = step(index["Запомнить меня"], "Запомнить меня", "Запомнить меня вкл")
        save = step(index["Сохранить"], "Сохранить")
        fake = FakeOpenAI([
            tool_reply(("run_plan", {"app": frame.window.process, "steps": [check]})),
            tool_reply(("refresh_screen", {"wait_ms": 50})),
            tool_reply(("run_plan", {"app": frame.window.process, "steps": [save]})),
            text_reply("Готово."),
        ])
        settings = LlmConfig.model_validate(
            {"profile": "ollama", "live_view": "image", "profiles": {"ollama": {"vision": True}}}
        )
        ask = StaticConfirmer(False)
        speaker = RecordingSpeaker()
        agent = Agent(
            settings, ActionExecutor(registry, SafetyPolicy(), ask, Mock()), speaker, screen=screen,
            client_factory=lambda: LlmClient(settings, factory=factory_for(fake)),
        )
        task = LiveTask(
            Mode.ACT, "window", threading.Event(), speaker.say, lambda: None, input_tick=lambda: None
        )
        result = while_pumping(lambda: agent.run("Отметь флажок и сохрани", task=task, live=True))
        pump(0.2)
        assert result.ok and result.requests == 4 and speaker.said == ["Готово."]
        assert form.clicked == [Form.REMEMBER, Form.SAVE] and form.checked() and not ask.questions
        for i, request in enumerate(fake.requests):
            body = str(request["messages"])
            assert body.count("data:image/") == 1
            assert ("«Запомнить меня» выкл" in body) == (i == 0)
            assert ("«Запомнить меня» вкл" in body) == (i > 0)
        if os.environ.get("GITHUB_ACTIONS"):
            with capfd.disabled():
                print(
                    "\n::notice title=Live / Свежий экран::На форме Win32 одна фраза, два нажатия. "
                    "Между ними экран обновился после действия и по запросу модели.",
                    flush=True,
                )

    @pytest.mark.parametrize("events", [False, True], ids=["busy", "idle"])
    @pytest.mark.parametrize("reveal_next", [True, False], ids=["appears", "adjacent"])
    def test_live_new_control_in_one_plan_on_windows(
        self, form: Form, registry: ActionRegistry, capfd: pytest.CaptureFixture[str],
        events: bool, reveal_next: bool, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Интервалы между настоящими WM_COMMAND. Ответ на запрос к Terra подставляем в HTTP."""
        import json
        from unittest.mock import Mock, patch

        from assistant.actions.executor import ActionExecutor
        from assistant.actions.screen import _Uia
        from assistant.live.desktop import Frame
        from assistant.live.task import LiveTask, Mode
        from assistant.llm.agent import Agent
        from assistant.safety.confirm import StaticConfirmer
        from assistant.safety.policy import SafetyPolicy
        from tests.conftest import RecordingSpeaker
        from tests.test_live_plan import step
        from tests.test_responses import Server, chatgpt, completed

        times: list[float] = []

        def reveal(control: int) -> None:
            times.append(time.perf_counter())
            if reveal_next and control == Form.SAVE:
                winapi.api().ShowWindow(form.remember, 5)

        if reveal_next:
            winapi.api().ShowWindow(form.remember, 0)
        form.on_click = reveal
        desktop = WindowsDesktop(skip_own=False)
        screen = Screen(desktop)
        frame = while_pumping(lambda: Frame.read(screen, vision=False), events=events)
        index = {e.name: i for i, e in enumerate(frame.visible, 1)}
        assert frame.window.hwnd == form.hwnd and ("Запомнить меня" not in index) == reveal_next
        check = step(index.get("Запомнить меня", 1), "Запомнить меня", "Запомнить меня вкл")
        if reveal_next:
            del check["element"]
            steps = [step(index["Сохранить"], "Сохранить", "Запомнить меня"), check]
            expected = [Form.SAVE, Form.REMEMBER]
        else:
            steps = [step(index[name], name) for name in ("Сохранить", "Отмена")]
            steps.append(check)
            expected = [Form.SAVE, Form.CANCEL, Form.REMEMBER]
        plan = {
            "app": frame.window.process, "steps": steps, "done": True, "summary": "Флажок установлен.",
        }
        fake = Server([completed({
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "run_plan", "arguments": json.dumps(plan), "status": "completed",
        })])
        cfg = chatgpt("gpt-6.1-terra")
        ask = StaticConfirmer(False)
        speaker = RecordingSpeaker()
        agent = Agent(
            cfg, ActionExecutor(registry, SafetyPolicy(), ask, Mock()), speaker, screen=screen,
            client_factory=lambda: fake.client(cfg),
        )
        task = LiveTask(
            Mode.ACT, "window", threading.Event(), speaker.say, lambda: None, input_tick=lambda: None
        )
        original = _Uia.elements
        scans: list[float] = []

        def measured(uia: _Uia, *args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            result = original(uia, *args, **kwargs)
            scans.append((time.perf_counter() - start) * 1000)
            return result

        monkeypatch.setattr(_Uia, "elements", measured)
        started = time.perf_counter()
        with patch.object(desktop, "screenshot", wraps=desktop.screenshot) as shot:
            result = while_pumping(
                lambda: agent.run("Нажми кнопки по порядку", task=task, live=True), events=events,
            )
        total = (time.perf_counter() - started) * 1000
        assert result.ok and result.requests == len(fake.requests) == 1
        assert fake.requests[0]["reasoning"] == {"effort": "low"}
        assert speaker.said == ["Флажок установлен."] and not ask.questions
        assert form.clicked == expected and form.checked()
        assert not shot.called and "data:image/" not in str(fake.requests)
        if reveal_next:
            assert "«Запомнить меня»" not in str(fake.requests)
        if os.environ.get("GITHUB_ACTIONS"):
            kind = "с обработкой событий" if events else "с паузой 10 мс на цикл"
            layout = "Первая кнопка открыла вторую" if reveal_next else "Три соседние кнопки"
            gaps = ", ".join(f"{(b - a) * 1000:.0f}" for a, b in zip(times, times[1:], strict=False))
            with capfd.disabled():
                print(
                    f"\n::notice title=Live / UI Automation::Win32. {layout}. "
                    f"Один запрос Terra low (имитация), 0 снимков. Между WM_COMMAND {gaps} мс. "
                    f"До первого {1000 * (times[0] - started):.0f} мс, всего {total:.0f} мс. "
                    f"Полных обходов {len(scans)} за {sum(scans):.0f} мс. Окно {kind}.",
                    flush=True,
                )
        if not reveal_next:
            # Только первый кадр. Все три цели и итоговое состояние проверены точечно.
            assert len(scans) == 1

    def test_live_probe_with_and_without_own_hwnd(self, form: Form) -> None:
        """Контроль без собственного HWND, как в браузере, ищется по точке через UIA."""
        from dataclasses import replace

        from assistant.live.desktop import Frame

        desktop = WindowsDesktop(skip_own=False)
        frame = while_pumping(lambda: Frame.read(Screen(desktop), vision=False), events=True)
        target = frame.seen.unique_control("Сохранить")
        for candidate in (target, replace(target, native_hwnd=0)):
            found = while_pumping(lambda item=candidate: desktop.live_state(form.hwnd, item), events=True)
            assert found == target
        assert user32.SetWindowTextW(form.save, "Другая кнопка")
        assert while_pumping(lambda: desktop.live_state(form.hwnd, target), events=True) is None
        assert not form.clicked

    def test_live_continues_when_invoke_blocks_on_modal_dialog(
        self, form: Form, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
    ) -> None:
        from assistant.actions.screen import _modal_active, _Uia
        from assistant.live.desktop import Frame, locate

        desktop = WindowsDesktop(skip_own=False)
        frame = while_pumping(lambda: Frame.read(Screen(desktop), vision=False), events=True)
        save = frame.seen.unique_control("Сохранить")
        dialogs: list[Form] = []
        release, returned = threading.Event(), threading.Event()
        detected = threading.Event()
        original = _Uia.press

        def modal(owner: int) -> bool:
            if not _modal_active(owner):
                return False
            detected.set()
            return True

        def open_dialog(control: int) -> None:
            if control == Form.SAVE:
                user32.EnableWindow(form.hwnd, False)
                dialogs.append(Form(owner=form.hwnd))

        def blocked(uia: _Uia, *args: Any, **kwargs: Any) -> str:
            try:
                result = original(uia, *args, **kwargs)
                # Некоторые провайдеры возвращаются асинхронно. Имитируем синхронный
                # возврат после закрытия диалога и в этом случае.
                release.wait(6)
                return result
            finally:
                returned.set()

        form.on_click = open_dialog
        monkeypatch.setattr(_Uia, "press", blocked)
        monkeypatch.setattr("assistant.actions.screen._modal_active", modal)
        try:
            started = time.perf_counter()
            while_pumping(
                lambda: desktop.press(
                    form.hwnd, lambda items: locate(items, save), target=save, guard=frame.guard,
                ),
                events=True,
            )
            elapsed = time.perf_counter() - started
            assert len(dialogs) == 1 and _modal_active(form.hwnd) and not returned.is_set()
            assert form.clicked == [Form.SAVE] and not dialogs[0].clicked
            with pytest.raises(ActionError):
                frame.guard()
            with capfd.disabled():
                print(
                    f"\n::notice title=Live / диалог::До перехода к диалогу {elapsed * 1000:.0f} мс.",
                    flush=True,
                )
            assert detected.is_set()
        finally:
            for dialog in dialogs:
                dialog.close()
            user32.EnableWindow(form.hwnd, True)
            release.set()
            pump(0.1, events=True)
        assert returned.wait(1)

    def test_live_recovers_before_pressing_native_button(
        self, form: Form, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
    ) -> None:
        """Сбой чтения одного дочернего элемента между двумя успешными обходами UIA."""
        from assistant.actions.screen import _Uia
        from assistant.live.desktop import Frame, locate

        desktop = WindowsDesktop(skip_own=False)
        screen = Screen(desktop)
        frame = while_pumping(lambda: Frame.read(screen, vision=True, prefer_tree=True), events=True)
        save = frame.seen.unique_control("Сохранить")
        assert frame.shot is None
        original = _Uia._element
        failures = 0

        def read(uia: _Uia, item: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal failures
            if not failures and item.CachedName == "Запомнить меня":
                failures += 1
                # Воспроизводим ValueError ctypes без гонки с закрытием настоящего окна.
                return ctypes.POINTER(ctypes.c_int)().contents
            return original(uia, item, *args, **kwargs)

        monkeypatch.setattr(_Uia, "_element", read)
        while_pumping(
            lambda: desktop.press(form.hwnd, lambda items: locate(items, save), guard=frame.guard),
            events=True,
        )
        pump(0.1)
        assert failures == 1 and form.clicked == [Form.SAVE]
        if os.environ.get("GITHUB_ACTIONS"):
            with capfd.disabled():
                print(
                    "\n::notice title=Live / восстановление окна::Win32, UI Automation. "
                    "Смоделирован ValueError ctypes при чтении флажка. После повторной проверки "
                    "кнопка «Сохранить» нажата ровно один раз.",
                    flush=True,
                )

    def test_turn_context_uses_monitor_or_controls(self, form: Form) -> None:
        screen = Screen(WindowsDesktop(skip_own=False))
        caption, image = while_pumping(lambda: screen.snapshot(True))
        assert "Проверка экрана" in caption and image and image.startswith(b"\xff\xd8")
        text, image = while_pumping(lambda: screen.snapshot(False))
        assert "Button «Сохранить»" in text and image is None
        assert screen.take_image() is None

    def test_describe_lists_controls_and_makes_shot(self, form: Form) -> None:
        screen = Screen(WindowsDesktop(skip_own=False))
        text = while_pumping(screen.describe)
        assert text.startswith("Окно «Проверка экрана»"), text
        assert re.search(r"- Button «Сохранить» \(\d+, \d+\) \d+×\d+", text), text
        assert "CheckBox «Запомнить меня»" in text
        image = screen.take_image()
        assert image is not None and image[:2] == b"\xff\xd8"

    @pytest.mark.parametrize(("choice", "expected"), [("save", Form.SAVE), ("discard", Form.DISCARD)])
    def test_owned_save_prompt_uses_uia(self, form: Form, choice: str, expected: int) -> None:
        # Изолированные окна теста. Чужие программы не перечисляем и не закрываем.
        user32.EnableWindow(form.hwnd, False)
        popup = Form(owner=form.hwnd)
        try:
            window = winapi.window_info(form.hwnd)
            assert closing._popup(window) == popup.hwnd
            ui = WindowsDesktop()
            controls = while_pumping(lambda: ui.dialog_elements(popup.hwnd))
            assert closing._recognize(window.title, "Проверка экрана", controls), controls

            def answer(text: str, valid: Callable[[], bool]) -> str:
                assert "Проверка экрана" in text and valid()
                return choice

            assert while_pumping(lambda: closing._respond(ui, window, popup.hwnd, answer, threading.Event()))
            pump(0.3)
            assert popup.clicked == [expected] and not form.clicked
        finally:
            user32.EnableWindow(form.hwnd, True)
            popup.close()

    def test_click_element_presses_button_and_toggles_checkbox(self, form: Form) -> None:
        screen = Screen(WindowsDesktop(skip_own=False))
        assert while_pumping(lambda: screen.click_element("сохранить")) == "Нажал кнопку «Сохранить»"
        pump(0.3)
        assert form.clicked == [Form.SAVE]
        result = while_pumping(lambda: screen.click_element("флажок запомнить"))
        assert result == "Переключил флажок «Запомнить меня»"
        pump(0.3)
        assert form.checked()
        with pytest.raises(ActionError, match="Не нашёл «Печать»"):
            while_pumping(lambda: screen.click_element("Печать"))

    def test_click_screen_hits_button_from_description(self, form: Form) -> None:
        # Координаты из описания (на снимке) пересчитываются обратно в экранные.
        screen = Screen(WindowsDesktop(skip_own=False))
        text = while_pumping(screen.describe)
        found = re.search(r"- Button «Отмена» \((\d+), (\d+)\)", text)
        assert found, text
        while_pumping(lambda: screen.click_point(int(found[1]), int(found[2])))
        pump(0.3)
        assert form.clicked == [Form.CANCEL]
