"""Проверки закрытия без отправки системных сообщений настоящим приложениям."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from assistant.actions import closing, windows
from assistant.actions.registry import ActionError, ActionRegistry
from assistant.actions.screen import Element, Rect
from tests.closing_fakes import FakeApps, question


def run() -> str:
    reg = ActionRegistry()
    windows.register(reg)
    action = reg.get("close_all_apps")
    return action.run(action.parse_args({}))


def test_only_normal_app_windows_in_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch)
    fake.controls.clear()
    base = fake.windows[1]
    fake.windows.update(
        {
            2: replace(base, hwnd=2, process="Explorer.exe", class_name="CabinetWClass"),
            3: replace(base, hwnd=3, pid=600),
            4: replace(base, hwnd=4, pid=601),
            5: replace(base, hwnd=5, process="Jarvis.exe"),
            6: replace(base, hwnd=6, process="JarvisConsole.exe"),
            7: replace(base, hwnd=7, class_name="Shell_TrayWnd"),
            8: replace(base, hwnd=8, process="explorer.exe", class_name="Other"),
            9: replace(base, hwnd=9, process="StartMenuExperienceHost.exe"),
            10: replace(base, hwnd=10, class_name="#32770"),
            11: replace(base, hwnd=11, process=""),
            900: replace(base, hwnd=900),
        }
    )
    fake.winapi.list_windows = lambda: [*fake.windows.values(), base]
    assert "закрыты" in run()
    assert fake.requests == [1, 2]  # два разных окна, не два процесса
    assert not fake.read and not fake.invocations


def test_desktop_and_preexisting_questions_remain_in_programs(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch, 3)
    fake.popups[2] = 1002
    del fake.controls[1003]
    assert "осталось открытых окон — 2" in run()
    assert fake.requests == [1, 3]
    assert not fake.read and not fake.invocations


def test_no_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch, 0)
    assert "Нет открытых" in run() and not fake.requests


def test_only_current_identity_can_receive_close(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch, 4)
    fake.winapi.window_pid = lambda h: 555 if h == 1 else fake.windows[h].pid
    fake.winapi.window_title = lambda h: "Уже другой файл" if h == 2 else fake.windows[h].title
    fake.blocked.add(3)
    fake.api.PostMessageW = lambda h, *args: fake.requests.append(h) or False
    assert "осталось" in run()
    assert fake.requests == [4] and not fake.read


@pytest.mark.parametrize(
    ("text", "labels", "choice", "expected"),
    [
        ("Сохранить изменения в файле?", ("&Да", "&Нет", "Отмена"), "discard", "&Нет"),
        ("Do you want to save changes to a?", ("Yes", "No", "Cancel"), "save", "Yes"),
        ("Save changes?", ("Save", "Don’t save", "Cancel"), "discard", "Don’t save"),
        ("Все изменения будут потеряны", ("Отмена", "Не сохранять", "Сохранить"), "save", "Сохранить"),
    ],
)
def test_invoke_only_selected_button(
    monkeypatch: pytest.MonkeyPatch, text: str, labels: tuple[str, ...], choice: str, expected: str
) -> None:
    fake = FakeApps(monkeypatch)
    fake.controls[1001] = question(text, labels)
    questions = []
    with closing.phone_dialogs(lambda q, valid: questions.append(q) or choice, threading.Event()):
        assert "закрыты" in run()
    assert len(questions) == 1 and text in questions[0] and "Файл 1.txt" in questions[0]
    assert fake.invocations == [(1001, expected)]


@pytest.mark.parametrize(
    "elements",
    [
        question("Закрыть без сохранения?", ("Да", "Нет", "Отмена")),
        question("Сохранить изменения?", ("Да", "Нет", "Нет")),
        question("Overwrite the file?", ("Yes", "No", "Cancel")),
        question("Are you sure you want to delete it?", ("Yes", "No", "Cancel")),
        question(buttons=("Сохранить", "Отмена")),
        question(buttons=("Сохранить", "Не сохранять", "Отмена", "Сохранить всё")),
        question() + [Element("CheckBox", "Для всех", Rect(1, 1, 10, 10))],
        question() + [Element("Edit", "Имя файла", Rect(1, 1, 10, 10))],
        [*question()[:-1], replace(question()[-1], enabled=False)],
        question("x" * 2500),
        [],
    ],
)
def test_unrecognized_question_stays_on_pc(monkeypatch: pytest.MonkeyPatch, elements: list[Element]) -> None:
    fake = FakeApps(monkeypatch)
    fake.controls[1001] = elements
    with closing.phone_dialogs(lambda *_: pytest.fail("Неоднозначный диалог"), threading.Event()):
        assert "осталось" in run()
    assert not fake.invocations


def test_save_as_and_uia_failure_do_not_prevent_other_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch, 3)
    read = fake.dialog_elements
    title = fake.winapi.window_title

    def maybe_fail(hwnd: int) -> list[Element]:
        if hwnd == 1001:
            raise ActionError("Программа не отвечает")
        return read(hwnd)

    fake.dialog_elements = maybe_fail
    fake.winapi.window_title = lambda h: "Сохранить как..." if h == 1002 else title(h)
    with closing.phone_dialogs(lambda *_: "save", threading.Event()):
        assert "осталось открытых окон — 2" in run()
    assert fake.invocations == [(1003, "Сохранить")]


@pytest.mark.parametrize("change", ["title", "body", "owner", "pid", "stopped", "before_invoke", "replaced"])
def test_stale_answers_never_discard(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    fake = FakeApps(monkeypatch)
    fake.controls[1001] = question("Сохранить изменения в " + "x" * 120 + "1?")
    stop = threading.Event()

    def respond(q, valid) -> str:
        assert valid()
        if change == "title":
            fake.windows[1] = replace(fake.windows[1], title="Новый документ")
        if change == "body":
            fake.controls[1001] = question("Сохранить изменения в " + "x" * 120 + "2?")
        if change == "owner":
            fake.api.GetWindow = lambda h, c: 1001 if h == 1 else 999
        if change == "pid":
            fake.winapi.window_pid = lambda h: 901
        if change == "stopped":
            stop.set()
        if change == "before_invoke":
            fake.before_invoke = stop.set
        if change == "replaced":
            fake.popups[1] = 1002
        return "discard"

    with closing.phone_dialogs(respond, stop):
        run()
    assert not fake.invocations


def test_late_controls_and_second_document_each_get_their_own_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeApps(monkeypatch)
    prompts: list[str] = []
    read = fake.dialog_elements
    first_read = True

    def show_after_render(hwnd: int) -> list[Element]:
        nonlocal first_read
        if first_read:
            first_read = False
            return []
        return read(hwnd)

    def advance(hwnd, choose, valid) -> bool:
        assert valid()
        button = choose(fake.controls[hwnd])
        fake.invocations.append((hwnd, button.name))
        if hwnd == 1001:
            fake.popups[1] = 1002
            fake.controls[1002] = question("Сохранить изменения во втором документе?")
        else:
            fake.closed.update([1, hwnd])
        return True

    fake.dialog_elements = show_after_render
    fake.invoke_dialog_button = advance
    with closing.phone_dialogs(lambda q, _: prompts.append(q) or "save", threading.Event()):
        assert "закрыты" in run()
    assert len(prompts) == 2 and "во втором" in prompts[1]
    assert fake.invocations == [(1001, "Сохранить"), (1002, "Сохранить")]


def test_followup_save_as_is_left_open(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch)
    prompts = []

    def open_save_as(hwnd, choose, valid) -> bool:
        assert choose(fake.controls[hwnd]).name == "Сохранить" and valid()
        fake.popups[1] = 1002
        fake.controls[1002] = question(buttons=("Сохранить", "Отмена"))
        return True

    fake.invoke_dialog_button = open_save_as
    with closing.phone_dialogs(lambda q, _: prompts.append(q) or "save", threading.Event()):
        assert "осталось" in run()
    assert len(prompts) == 1 and fake.read == [1001, 1002]


def test_no_phone_callback_after_exit_or_on_another_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch)
    with closing.phone_dialogs(lambda *_: pytest.fail("Не с телефона"), threading.Event()):
        thread = threading.Thread(target=run)
        thread.start()
        thread.join(timeout=3)
        assert not thread.is_alive()
    fake.popups.clear()
    assert "осталось" in run()
    assert fake.requests == [1, 1] and not fake.read


def test_stop_before_dispatch_keeps_all_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeApps(monkeypatch, 2)
    stop = threading.Event()
    stop.set()
    with closing.phone_dialogs(None, stop):
        assert "остановлено" in run()
    assert not fake.requests
