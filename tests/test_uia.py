"""Некорректные данные провайдера UI Automation между вызовами COM."""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from assistant.actions import screen
from assistant.actions.registry import ActionError
from assistant.actions.screen import (
    UIA_IS_PASSWORD,
    UIA_SELECTION_ITEM_IS_SELECTED,
    UIA_TOGGLE_STATE,
    Rect,
    _Uia,
)


class Control:
    CachedControlType = 50000
    CachedBoundingRectangle = Rect(10, 10, 110, 30)
    CachedIsEnabled = True
    CachedIsPassword = False
    CachedHasKeyboardFocus = False
    CachedIsOffscreen = False
    CachedAutomationId = "save"
    CachedName = "Сохранить"

    def GetCachedPropertyValue(self, prop: int) -> int:
        return 1


class Broken(Control):
    @property
    def CachedBoundingRectangle(self) -> Rect:
        # Поведение ctypes при чтении пустого указателя устаревшего элемента.
        return ctypes.POINTER(ctypes.c_int)().contents  # type: ignore[return-value]


def collection(*children: object) -> SimpleNamespace:
    return SimpleNamespace(Length=len(children), GetElement=children.__getitem__)


def provider(*reads: object) -> _Uia:
    uia = _Uia.none()
    uia.automation = Mock()
    uia.automation.ElementFromHandle.return_value.FindAllBuildCache.side_effect = reads
    return uia


@pytest.mark.parametrize("kind,prop", [(50002, UIA_TOGGLE_STATE), (50007, UIA_SELECTION_ITEM_IS_SELECTED)])
@pytest.mark.parametrize("error", [ValueError, OSError, ZeroDivisionError, NotImplementedError])
def test_bad_optional_state_does_not_invalidate_the_window(kind, prop, error) -> None:
    bad = Control()
    bad.CachedControlType = kind
    bad.GetCachedPropertyValue = Mock(side_effect=error("bad variant"))
    good = Control()
    good.CachedControlType = kind
    uia = provider(collection(bad, good))
    a, b = uia.elements(42, details=True)
    bad.GetCachedPropertyValue.assert_called_once_with(prop)
    assert a[0].state == "" and a[1] is bad
    assert b[0].state == ("вкл" if kind == 50002 else "выбрано") and b[1] is good
    assert uia.automation.ElementFromHandle.call_count == 1


@pytest.mark.parametrize("first", [
    None, ValueError("NULL pointer access"), OSError("element unavailable"),
    collection(Broken()), collection(None),
])
def test_stale_tree_or_child_is_read_again_before_input(first) -> None:
    button = Control()
    uia = provider(first, collection(button))
    [(element, native)] = uia.elements(42, details=True)
    assert native is button and element.name == "Сохранить" and element.automation_id == "save"
    assert uia.automation.ElementFromHandle.call_count == 2


def test_a_broken_child_does_not_hide_the_others_but_cannot_shift_a_click() -> None:
    button = Control()
    tree = collection(Broken(), button)
    uia = provider(tree, tree, tree, tree)
    [(element, native)] = uia.elements(42, details=True)
    assert native is button and element.name == "Сохранить"
    with pytest.raises(ActionError):
        uia.elements(42, details=True, require_complete=True)


@pytest.mark.parametrize("tree", [collection(Broken()), ValueError("личный заголовок"), None])
def test_total_read_failure_is_not_an_empty_window(tree, caplog: pytest.LogCaptureFixture) -> None:
    uia = provider(tree, tree)
    with pytest.raises(ActionError) as caught:
        uia.elements(42, details=True)
    assert "окн" in str(caught.value) and "Error" not in str(caught.value)
    assert "личный заголовок" not in str(caught.value) + caplog.text
    assert uia.automation.ElementFromHandle.call_count == 2
    assert provider(collection()).elements(42, details=True) == []


@pytest.mark.parametrize("details", [False, True])
def test_password_never_reads_or_reports_label(details: bool) -> None:
    class Password(Control):
        CachedIsPassword = True
        CachedAutomationId = "секрет"

        @property
        def CachedName(self) -> str:
            raise AssertionError("имя закрытого поля не нужно читать")

    uia = provider(collection(Password()))
    [(element, _)] = uia.elements(42, details=details)
    assert element.password and not element.enabled and element.name == "Поле пароля"
    assert not element.automation_id
    uia.automation.CreateCacheRequest.return_value.AddProperty.assert_any_call(UIA_IS_PASSWORD)


def test_failed_password_check_never_exposes_text_or_permits_input() -> None:
    class Unknown(Control):
        @property
        def CachedIsPassword(self) -> bool:
            raise ValueError("поле пропало")

        @property
        def CachedName(self) -> str:
            raise AssertionError("сначала нужно проверить защиту поля")

    tree = collection(Unknown(), Control())
    uia = provider(tree, tree)
    items = uia.elements(42, details=True)
    assert [e.name for e, _ in items if e.enabled] == ["Сохранить"]


def test_reduced_cache_still_checks_visibility_and_password() -> None:
    hidden = Control()
    hidden.CachedIsOffscreen = True
    button = Control()
    uia = provider(ValueError("provider"), collection(hidden, button))
    normal, reduced = Mock(), Mock()
    uia.automation.CreateCacheRequest.side_effect = [normal, reduced]
    [(element, native)] = uia.elements(42, details=True, require_complete=True)
    assert native is button and element.name == "Сохранить"
    normal.AddProperty.assert_any_call(UIA_TOGGLE_STATE)
    reduced.AddProperty.assert_any_call(UIA_IS_PASSWORD)
    assert UIA_TOGGLE_STATE not in [call.args[0] for call in reduced.AddProperty.call_args_list]


def test_press_failure_is_never_retried_or_disclosed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    uia = provider(collection(Control()))
    calls = []

    def invoke(native, element, hwnd, pressing: threading.Event, check, *, guarded: bool) -> None:
        check()
        pressing.set()
        calls.append(hwnd)
        raise ValueError("личный заголовок")

    monkeypatch.setitem(sys.modules, "comtypes", Mock())
    monkeypatch.setattr(screen.winapi, "IS_WINDOWS", True)
    monkeypatch.setattr(screen, "_per_monitor_dpi", lambda: None)
    monkeypatch.setattr(screen, "_Uia", lambda lock: uia)
    monkeypatch.setattr(uia, "press", invoke)
    with pytest.raises(ActionError, match="результат действия") as caught:
        screen.WindowsDesktop().press(42, lambda rows: rows[0], guard=lambda: None)
    assert calls == [42]
    assert "личный заголовок" not in str(caught.value) + caplog.text
    assert "ValueError" not in str(caught.value)


@pytest.mark.parametrize("child", [0, 99])
def test_probe_reads_exact_target_again_without_enumerating_siblings(
    child: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = provider()
    uia.module = Mock()
    old = Control()
    old.CachedNativeWindowHandle = child
    target = uia._element(old, False, True, with_state=True)
    current = Control()
    current.CachedNativeWindowHandle = child
    current.CachedHasKeyboardFocus = True
    hit = Mock(return_value=child or 42)
    monkeypatch.setattr(screen, "_check_point", hit)
    query = (
        uia.automation.ElementFromHandleBuildCache if child else uia.automation.ElementFromPointBuildCache
    )
    query.return_value = current
    assert uia.probe(42, target) == (replace(target, focused=True), current)
    query.assert_called_once()
    hit.assert_called_once_with(42, *target.rect.center)
    uia.automation.ElementFromHandle.assert_not_called()


@pytest.mark.parametrize(("attribute", "value"), [
    ("CachedControlType", 50002),
    ("CachedName", "Удалить"),
    ("CachedAutomationId", "other"),
    ("CachedIsEnabled", False),
    ("CachedIsPassword", True),
    ("CachedIsOffscreen", True),
    ("CachedBoundingRectangle", Rect(11, 10, 111, 30)),
    ("CachedNativeWindowHandle", 999),
])
def test_probe_never_accepts_a_changed_target(
    attribute: str, value: object, monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = provider()
    monkeypatch.setattr(screen, "_check_point", lambda *_: 99)
    current = Control()
    current.CachedNativeWindowHandle = 99
    target = uia._element(current, False, True, with_state=True)
    setattr(current, attribute, value)
    uia.automation.ElementFromHandleBuildCache.return_value = current
    assert uia.probe(42, target) is None
    assert uia.probe(42, target, state_change=True) is None


def test_probe_state_changes_only_allowed_as_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    uia = provider()
    monkeypatch.setattr(screen, "_check_point", lambda *_: 99)
    current = Control()
    current.CachedNativeWindowHandle = 99
    current.CachedControlType = 50002
    target = uia._element(current, False, True, with_state=True)
    current.GetCachedPropertyValue = Mock(return_value=0)
    uia.automation.ElementFromHandleBuildCache.return_value = current
    assert target.state == "вкл"
    assert uia.probe(42, target) is None
    assert uia.probe(42, target, state_change=True) == (replace(target, state="выкл"), current)


@pytest.mark.parametrize("why", ["ok", "password", "gone", "pid", "stale", "offscreen"])
def test_focused_field_needs_the_active_process_and_password_check(
    why: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = provider()
    field = Control()
    field.CachedControlType = 50004
    field.CachedProcessId = 123
    field.CachedHasKeyboardFocus = why != "stale"
    field.CachedIsPassword = why == "password"
    field.CachedIsOffscreen = why == "offscreen"
    query = uia.automation.GetFocusedElementBuildCache
    query.return_value = None if why == "gone" else field
    monkeypatch.setattr(screen.winapi, "window_pid", lambda hwnd: 99 if why == "pid" else 123)
    monkeypatch.setattr(screen, "_check_point", lambda *_: 42)
    if why == "password":
        with pytest.raises(ActionError, match="пароля"):
            uia.focus(42)
    elif why == "ok":
        actual = uia.focus(42)
        assert actual and actual.kind == "Edit" and actual.focused
    else:
        assert uia.focus(42) is None
    query.assert_called_once()
    uia.automation.ElementFromHandle.assert_not_called()


@pytest.mark.parametrize("case", ["modal", "enabled", "hidden", "other", "unrelated", "no_focus", "gone"])
def test_only_a_foreground_modal_of_the_blocked_window_can_release_invoke(
    case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = Mock()
    api.GetForegroundWindow.return_value = 0 if case == "no_focus" else 8
    api.IsWindowEnabled.side_effect = lambda hwnd: hwnd == 8 or case == "enabled"
    api.IsWindowVisible.return_value = case != "hidden"
    api.GetWindow.return_value = 9 if case == "unrelated" else 7
    monkeypatch.setattr(screen.winapi, "api", lambda: api)
    ids = {7: 0 if case == "gone" else 123, 8: 456 if case == "other" else 123}
    monkeypatch.setattr(screen.winapi, "window_pid", ids.get)
    assert screen._modal_active(7) == (case == "modal")


@pytest.mark.parametrize("child", ["text", "image", "another_button", "password", "link", "wrong_parent"])
def test_probe_can_climb_from_the_caption_but_not_another_control(
    child: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = provider()
    uia.module = Mock()
    monkeypatch.setattr(screen, "_check_point", lambda *_: 42)
    target = uia._element(Control(), False, True, with_state=True)
    label = Control()
    label.CachedControlType = {"another_button": 50000, "image": 50006, "link": 50005}.get(child, 50020)
    label.CachedIsPassword = child == "password"
    label.CachedAutomationId = "inner"
    label.CachedBoundingRectangle = Rect(25, 14, 85, 26)
    uia.automation.ElementFromPointBuildCache.return_value = label
    parent = Control()
    if child == "wrong_parent":
        parent.CachedName = "Удалить"
    climb = uia.automation.ControlViewWalker.GetParentElementBuildCache
    climb.return_value = parent
    if child in ("text", "image"):
        assert uia.probe(42, target) == (target, parent)
        climb.assert_called_once()
    else:
        assert uia.probe(42, target) is None
        if child != "wrong_parent":
            climb.assert_not_called()


@pytest.mark.parametrize("pattern", [False, True])
def test_password_flag_changed_immediately_before_input_never_reads_name_or_clicks(
    pattern: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import PropertyMock

    uia = provider()
    uia.module = Mock()
    native = Mock()
    native.CurrentIsPassword = True
    type(native).CurrentName = PropertyMock(side_effect=AssertionError("не читать секрет"))
    if not pattern:
        native.GetCurrentPattern.return_value = None
    sent = threading.Event()
    monkeypatch.setattr(screen.winapi, "wait_modifiers_released", lambda: None)
    target = uia._element(Control(), False, True, with_state=True)
    with pytest.raises(ActionError, match="изменился"):
        uia.press(native, target, 42, sent, lambda: None, guarded=True)
    assert not sent.is_set()
