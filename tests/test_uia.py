"""Некорректные данные провайдера UI Automation между вызовами COM."""

from __future__ import annotations

import ctypes
import sys
import threading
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
