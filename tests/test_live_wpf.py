"""Соседние виртуальные кнопки WPF. Интервалы измеряет сама программа в другом процессе."""

import json
import os
import subprocess
import sys
import threading
from typing import Any
from unittest.mock import Mock

import pytest

from assistant.actions import winapi
from assistant.actions.executor import ActionExecutor, StepStatus
from assistant.actions.registry import ActionRegistry
from assistant.actions.screen import Screen, WindowsDesktop, _Uia
from assistant.live.desktop import Frame
from assistant.live.runner import run_plan
from assistant.live.task import LiveTask, Mode
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy
from tests.conftest import wait_until
from tests.test_live_plan import step

pytestmark = [
    pytest.mark.windows,
    pytest.mark.desktop,
    pytest.mark.skipif(
        sys.platform != "win32" or os.environ.get("JARVIS_DESKTOP_TESTS") != "1",
        reason="нужен интерактивный рабочий стол Windows",
    ),
]

# У всех 80 кнопок, в отличие от классических Win32 BUTTON, один общий HWND.
# Записываем метки времени в память. Печать или запись в файл между кликами исказили бы замер.
_WPF = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework
$window = New-Object System.Windows.Window
$window.Width = 710
$window.Height = 430
$window.WindowStartupLocation = 'CenterScreen'
$box = New-Object System.Windows.Controls.StackPanel
$field = New-Object System.Windows.Controls.TextBox
$field.Name = 'Entry'
$field.Height = 26
[void]$box.Children.Add($field)
$grid = New-Object System.Windows.Controls.Primitives.UniformGrid
$grid.Columns = 8
$grid.Height = 340
[void]$box.Children.Add($grid)
$window.Content = $box
$clock = [Diagnostics.Stopwatch]::StartNew()
$events = [Collections.Generic.List[string]]::new()
foreach ($index in 1..80) {
    $button = New-Object System.Windows.Controls.Button
    $button.Content = "Key$index"
    $button.Name = "Key$index"
    $button.Add_Click({
        param($source, $eventArgs)
        $events.Add(('{0} {1}' -f $source.Content, $clock.ElapsedMilliseconds))
        if ($events.Count % 3 -eq 0) { $window.Title = "JarvisTest $($events.Count)" }
    })
    [void]$grid.Children.Add($button)
}
$window.Add_ContentRendered({
    [void]$window.Activate()
    [void]$field.Focus()
    $window.Title = 'JarvisTest 0'
})
[void]$window.ShowDialog()
$events | ForEach-Object { [Console]::WriteLine($_) }
"""


def test_two_series_in_external_wpf_window(
    registry: ActionRegistry, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    from tests.test_windows import activate_or_skip

    desktop = WindowsDesktop(skip_own=False)
    screen = Screen(desktop)
    ask = StaticConfirmer(False)
    executor = ActionExecutor(registry, SafetyPolicy(), ask, Mock())
    labels = ("Key34", "Key35", "Key36")
    scans = 0
    original = _Uia.elements

    def measure(self: _Uia, *args: Any, **kwargs: Any) -> Any:
        nonlocal scans
        scans += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_Uia, "elements", measure)
    counts = []
    app = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", _WPF],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=0x08000000,
    )
    hwnd = 0

    def ready() -> bool:
        nonlocal hwnd
        for window in winapi.list_windows():
            if window.pid == app.pid and window.title == "JarvisTest 0":
                hwnd = window.hwnd
                return True
        return app.poll() is not None

    try:
        assert wait_until(ready, timeout=25)
        assert hwnd, app.communicate(timeout=3)
        activate_or_skip(hwnd)
        field = desktop.live_focus(hwnd)
        assert field and field.kind == "Edit" and field.focused and field.automation_id == "Entry"
        for index in (1, 2):
            frame = Frame.read(screen, vision=False)
            assert frame.window.pid == app.pid and frame.window.hwnd == hwnd
            for label in labels:
                assert [item.kind for item in frame.visible if item.name == label] == ["Button"]
            ids = {item.name: n for n, item in enumerate(frame.visible, 1)}
            if not counts and os.environ.get("GITHUB_ACTIONS"):
                target = frame.visible[ids[labels[0]] - 1]
                roles = [e.kind for e in frame.seen.elements if e.name == target.name]
                with capfd.disabled():
                    print(
                        f"\n::notice title=Live / WPF::По одной подписи UIA возвращает {roles}. "
                        "В плане одна кнопка.", flush=True,
                    )
            steps = [step(ids[label], label) for label in labels]
            payload = json.dumps({"app": frame.window.process, "steps": steps})
            task = LiveTask(Mode.ACT, "wpf", threading.Event(), print, lambda: None, input_tick=lambda: None)
            before = scans
            with monkeypatch.context() as settings:
                if index == 1:
                    # Контрольная серия тем же исполнителем с полным обходом перед каждым нажатием.
                    settings.setattr(_Uia, "probe", lambda *args, **kwargs: None)
                result = run_plan(
                    payload, frame=frame, executor=executor, task=task, phrase="Проверка кнопок",
                    confirmer=ask, time_left=lambda: 30,
                )
            assert result.status == StepStatus.DONE, result.text
            assert wait_until(lambda n=index: winapi.window_title(hwnd) == f"JarvisTest {n * 3}")
            counts.append(scans - before)
        assert not ask.questions
    finally:
        if hwnd and winapi.window_pid(hwnd) == app.pid:
            winapi.api().PostMessageW(hwnd, winapi.WM_CLOSE, 0, 0)
        try:
            output, error = app.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            app.kill()
            app.wait()
            raise
    assert app.returncode == 0, error
    events = [line.split() for line in output.decode("ascii").splitlines() if line.strip()]
    assert [name for name, _ in events] == [*labels, *labels]
    times = [int(t) for _, t in events]
    if os.environ.get("GITHUB_ACTIONS"):
        with capfd.disabled():
            print(
                f"\n::notice title=Live / WPF::80 кнопок в отдельной программе. Между событиями Click "
                f"с полным обходом {times[1] - times[0]} и {times[2] - times[1]} мс, "
                f"с проверкой цели {times[4] - times[3]} и {times[5] - times[4]} мс. "
                f"Обходы между получением плана и последним нажатием {counts}.",
                flush=True,
            )
    assert counts == [3, 0]
