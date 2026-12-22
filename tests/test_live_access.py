"""Подтверждения на границе одного действия, одной фразы и срока доступа Live."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import Mock

import pytest

from assistant.actions.executor import ActionExecutor, StepStatus
from assistant.actions.registry import ActionRegistry, Risk
from assistant.live.access import LiveAccess
from assistant.live.task import LiveTask, Mode
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy


def task(mode: Mode = Mode.ACT) -> LiveTask:
    return LiveTask(mode, "live", threading.Event(), Mock(), Mock(), input_tick=lambda: None)


@pytest.fixture
def executor() -> ActionExecutor:
    reg = ActionRegistry()

    @reg.action("run_shell", "Команда")
    def shell(command: str) -> str:
        return command

    @reg.action("delete_file", "Удаление", risk=Risk.CONFIRM)
    def delete(path: str) -> str:
        return path

    @reg.action("shutdown", "Выключить")
    def shutdown() -> str:
        pytest.fail("Выключение без подтверждения")

    @reg.action("restart", "Перезагрузить", risk=Risk.CONFIRM)
    def restart() -> str:
        pytest.fail("Перезагрузка без подтверждения")

    return ActionExecutor(reg, SafetyPolicy(confirm_powershell=True), StaticConfirmer(False), Mock())


@pytest.mark.parametrize("access", ["month", "full"])
@pytest.mark.parametrize("source", ["local", "llm", "phone"])
def test_access_only_for_real_live_tasks(executor: ActionExecutor, access: str, source: str) -> None:
    executor.policy.live_access = LiveAccess().select(access)
    program = executor.plan([("run_shell", {"command": "Get-Date"}), ("delete_file", {"path": "draft"})])
    assert executor.run(program, source=source, live=task(), require_confirm=True).ok
    assert executor.run(program, source=source, live=task(), mandatory=True).ok
    assert not executor.confirmer.questions
    # В обычном режиме права остаются прежними.
    assert executor.run(program, source=source).status == StepStatus.CANCELLED
    assert len(executor.confirmer.questions) == 1
    executor.policy.live_access = LiveAccess()
    assert executor.run(program, source=source, live=task()).status == StepStatus.CANCELLED
    assert len(executor.confirmer.questions) == 2


class DirectPhone(StaticConfirmer):
    def confirm_optional(self, question: str) -> bool:
        return True


@pytest.mark.parametrize("access", ["ask", "month", "full"])
@pytest.mark.parametrize(
    "name,command,expected",
    [
        ("shutdown", "", "Выключить компьютер?"),
        ("restart", "", "Перезагрузить компьютер?"),
        ("run_shell", "Stop-Computer", "Выключить компьютер?"),
        ("run_shell", "shutdown /s /t 0", "Выключить компьютер?"),
        ("run_shell", "shutdown.exe -r -t 10", "Перезагрузить компьютер?"),
        ("run_shell", "Restart-Computer", "Перезагрузить компьютер?"),
    ],
)
def test_power_cannot_be_auto_approved_in_live(
    executor: ActionExecutor, access: str, name: str, command: str, expected: str
) -> None:
    executor.policy.live_access = LiveAccess().select(access)
    executor.policy.confirm_powershell = False
    phone = DirectPhone(False)
    program = executor.plan(
        [
            ("run_shell", {"command": "Get-Date"}),
            (name, {"command": command} if command else {}),
        ]
    )
    outcome = executor.run(program, live=task(), source="phone", confirmer=phone, question="Проверить?")
    assert outcome.status == StepStatus.CANCELLED and not outcome.steps
    assert len(phone.questions) == 1 and phone.questions[0].startswith(expected)


@pytest.mark.parametrize("command", ["format D:", "Restart-Computer; format D:"])
def test_no_live_access_can_override_denials(executor: ActionExecutor, command: str) -> None:
    executor.policy = SafetyPolicy(["delete_file"], live_access=LiveAccess(mode="full"))
    for action in (("run_shell", {"command": command}), ("delete_file", {"path": "draft"})):
        result = executor.run(executor.plan([action]), live=task(), source="llm")
        assert result.status == StepStatus.FORBIDDEN
    assert not executor.confirmer.questions


@pytest.mark.parametrize("change", ["expire", "revoke"])
def test_permissions_checked_between_steps_of_local_macro(
    executor: ActionExecutor, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    now = 1_800_000_000
    monkeypatch.setattr("assistant.live.access.time", lambda: now)
    executor.policy.live_access = LiveAccess().select("month")
    program = executor.plan([("delete_file", {"path": "first"}), ("delete_file", {"path": "second"})])

    def changed(*_: Any) -> None:
        nonlocal now
        if change == "expire":
            now = executor.policy.live_access.expires_at
        else:
            executor.policy.live_access = LiveAccess()

    result = executor.run(program, source="local", live=task(), on_step=changed)
    assert result.status == StepStatus.CANCELLED
    assert [s.text for s in result.steps] == ["first"]
    assert len(executor.confirmer.questions) == 1


@pytest.mark.parametrize("preview", ["plan", "dry-run"])
def test_live_access_does_not_activate_preview(executor: ActionExecutor, preview: str) -> None:
    executor.policy.live_access = LiveAccess(mode="full")
    executor.dry_run = preview == "dry-run"
    program = executor.plan([("restart", {})])
    live = task(Mode.PLAN if preview == "plan" else Mode.ACT)
    assert executor.run(program, source="local", live=live).status == StepStatus.DRY_RUN
    assert not executor.confirmer.questions


def test_live_restart_rule_does_not_change_one_shot_phone_commands(executor: ActionExecutor) -> None:
    executor.policy.live_access = LiveAccess(mode="full")
    phone = DirectPhone(False)
    program = executor.plan([("run_shell", {"command": "Restart-Computer"})])
    assert executor.run(program, source="phone", confirmer=phone).ok
    assert not phone.questions
    assert executor.run(program, source="phone", confirmer=phone, live=task()).status == StepStatus.CANCELLED
    assert len(phone.questions) == 1 and phone.questions[0].startswith("Перезагрузить компьютер?")


def test_revoking_during_target_check_stops_input(executor: ActionExecutor) -> None:
    executor.policy.live_access = LiveAccess(mode="full")

    def revoke() -> None:
        executor.policy.live_access = LiveAccess()

    program = executor.plan([("delete_file", {"path": "draft"})])
    result = executor.run(program, source="llm", live=task(), ready=revoke)
    assert result.status == StepStatus.FAILED
    assert "Доступ к ПК изменился" in result.last_text
    assert executor.run(program, source="llm", live=task()).status == StepStatus.CANCELLED
    assert len(executor.confirmer.questions) == 1
