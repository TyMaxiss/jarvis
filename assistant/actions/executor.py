"""Выполнение действий: проверка аргументов, политика, подтверждение, журнал, dry-run."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from assistant.actions.registry import Action, ActionError, ActionRegistry
from assistant.journal import ActionJournal
from assistant.live.risk import NAVIGATION_TOOLS, power_question, sensitive, step_title
from assistant.live.task import LiveTask, Mode
from assistant.safety.confirm import Confirmer
from assistant.safety.policy import SafetyPolicy, Verdict

log = logging.getLogger(__name__)

_INPUT = {"click_ui_element", "click_screen", "mouse_click", "type_text", "hotkey", "scroll"}
_ON_DESKTOP = _INPUT | NAVIGATION_TOOLS


class StepStatus(StrEnum):
    """Итог выполнения шага."""

    DONE = "done"
    FAILED = "failed"
    FORBIDDEN = "forbidden"
    CANCELLED = "cancelled"
    DRY_RUN = "dry_run"


@dataclass(frozen=True)
class PlannedStep:
    """Действие с уже проверенными аргументами."""

    action: Action
    args: BaseModel
    # Привязка ввода к проверяемому окну. Через аргументы команд из YAML
    # и инструментов модели задать эти поля нельзя.
    live_click_risk: bool | None = None
    live_power_question: str = ""

    def sensitive_in_live(self) -> bool:
        if self.action.name in ("click_ui_element", "click_screen") and self.live_click_risk is not None:
            return self.live_click_risk
        return sensitive(self.action.name, self.args_dict())

    def describe(self) -> str:
        """Короткая запись вида volume_set(percent=50) для логов и вопросов."""
        values = ", ".join(f"{k}={v!r}" for k, v in self.args_dict().items())
        return f"{self.action.name}({values})"

    def args_dict(self) -> dict[str, Any]:
        """Аргументы в виде словаря (для журнала)."""
        return self.args.model_dump(mode="json")


@dataclass(frozen=True)
class StepResult:
    """Результат одного шага."""

    action: str
    args: dict[str, Any]
    status: StepStatus
    text: str
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        """Шаг выполнен (или имитирован в dry-run)."""
        return self.status in (StepStatus.DONE, StepStatus.DRY_RUN)


@dataclass
class RunResult:
    """Результат выполнения последовательности шагов."""

    steps: list[StepResult] = field(default_factory=list)
    status: StepStatus = StepStatus.DONE

    @property
    def ok(self) -> bool:
        """Все шаги выполнены."""
        return self.status in (StepStatus.DONE, StepStatus.DRY_RUN)

    @property
    def last_text(self) -> str:
        """Текст результата последнего шага (для reply «{result}»)."""
        return self.steps[-1].text if self.steps else ""


class ActionExecutor:
    """Выполняет действия из реестра с учётом политики безопасности.

    Args:
        registry: реестр действий.
        policy: политика безопасности.
        confirmer: способ спросить подтверждение у пользователя.
        journal: журнал действий.
        dry_run: только логировать действия, не выполняя их.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        policy: SafetyPolicy,
        confirmer: Confirmer,
        journal: ActionJournal,
        *,
        dry_run: bool = False,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.confirmer = confirmer
        self.journal = journal
        self.dry_run = dry_run

    def plan(self, steps: Iterable[tuple[str, Mapping[str, Any] | None]]) -> list[PlannedStep]:
        """Проверяет имена действий и аргументы до начала выполнения.

        Raises:
            UnknownActionError: неизвестное действие.
            ArgsError: аргументы не подходят под схему.
        """
        planned = []
        for name, raw_args in steps:
            action = self.registry.get(name)
            planned.append(PlannedStep(action, action.parse_args(raw_args)))
        return planned

    def run(
        self,
        planned: list[PlannedStep],
        *,
        source: str,
        command_id: str | None = None,
        phrase: str | None = None,
        require_confirm: bool = False,
        question: str | None = None,
        confirmer: Confirmer | None = None,
        on_step: Callable[[int, int, StepResult], None] | None = None,
        request: str | None = None,
        cancel: threading.Event | None = None,
        live: LiveTask | None = None,
        live_index: int | None = None,
        mandatory: bool = False,
        ready: Callable[[], None] | None = None,
    ) -> RunResult:
        """Выполняет шаги по порядку; при первой ошибке останавливается.

        Перед выполнением проверяется политика для всех шагов: если хоть один запрещён,
        не выполняется ничего; если хоть один требует подтверждения, вопрос задаётся
        один раз на всю последовательность.

        Args:
            planned: шаги из plan().
            source: откуда пришла команда: local, llm, hotkey…
            command_id: id YAML-команды (для журнала).
            phrase: исходная фраза пользователя (для журнала).
            require_confirm: команда сама требует подтверждения (confirm: true в YAML).
            question: текст вопроса; по умолчанию собирается из описаний шагов.
            confirmer: как спросить подтверждение (голосом или в консоли); по умолчанию —
                способ, заданный при создании исполнителя.
            on_step: вызывается после каждого шага с его номером, числом шагов и итогом.
            request: id фразы, к которой относятся шаги (для журнала и Истории).
            cancel: после остановки не запрашивать подтверждение и не начинать следующие шаги.
            live: состояние задачи. План и подсказки никогда не вызывают функцию действия.
            live_index: номер одного шага из уже показанного плана.
            mandatory: в режиме «Спрашивать» вопрос нужен и на привязанном телефоне.
            ready: перепроверить цель непосредственно перед вводом, в том числе после вопроса.
        """
        context = {"source": source, "command_id": command_id, "phrase": phrase, "request": request}
        approver = confirmer or self.confirmer
        # У команд с привязанного телефона своя настройка, в том числе у шагов модели.
        ask_shell = getattr(approver, "confirm_powershell", self.policy.confirm_powershell)
        decisions = [
            self.policy.evaluate(step.action, step.args, confirm_powershell=ask_shell, live=live is not None)
            for step in planned
        ]

        forbidden = [(s, d) for s, d in zip(planned, decisions, strict=True) if d.verdict is Verdict.FORBID]
        if forbidden:
            step, decision = forbidden[0]
            text = f"Действие {step.action.name} запрещено: {decision.reason}"
            log.warning("%s (%s)", text, step.describe())
            self._journal(step, StepStatus.FORBIDDEN, text, 0.0, context)
            return RunResult([StepResult(step.action.name, step.args_dict(), StepStatus.FORBIDDEN, text)],
                             StepStatus.FORBIDDEN)  # fmt: skip

        if cancel is not None and cancel.is_set():
            return RunResult([], StepStatus.CANCELLED)
        demonstrating = live is not None and live.mode != Mode.ACT
        start = 0
        if live is not None:
            guarded = live_index is not None or any(s.action.name in _ON_DESKTOP for s in planned)
            if not live.checkpoint(hands_off=guarded):
                return RunResult([], StepStatus.CANCELLED)
            if live_index is None:
                start = live.present(
                    [step_title(s.action.name, s.action.description, s.args_dict()) for s in planned]
                )
            else:
                start = live_index - 1
            mandatory |= any(
                s.sensitive_in_live() or (s.action.name == "write_file" and d.verdict is Verdict.CONFIRM)
                for s, d in zip(planned, decisions, strict=True)
            )
            if live_index is not None and not live.step(live_index):
                return RunResult([], StepStatus.CANCELLED)
        required = next((d.required_question for d in decisions if d.required_question), "")
        if live is not None and not required:
            for item in planned:
                required = item.live_power_question
                if not required and item.action.name == "click_ui_element" and item.live_click_risk is None:
                    required = power_question(str(item.args_dict().get("text", "")))
                if required:
                    break
        pending = bool(required) or mandatory or require_confirm or any(
            d.verdict is Verdict.CONFIRM for d in decisions
        )

        def approved() -> bool:
            reasons = {d.reason for d in decisions if d.reason}
            text = question or "Выполнить: " + "; ".join(s.action.description for s in planned)
            if reasons:
                text += f" ({', '.join(sorted(reasons))})"
            # Вопрос о питании должен быть виден и в сценарии с произвольным названием.
            if required:
                text = (
                    required
                    if len(planned) == 1 and planned[0].action.name in ("shutdown", "restart")
                    else f"{required} {text}"
                )
                ask = approver.confirm
            elif mandatory:
                ask = approver.confirm
            else:
                ask = getattr(approver, "confirm_optional", approver.confirm)
            while True:
                if live and not live.checkpoint():
                    return False
                revision = live.revision if live else 0
                before = time.monotonic()
                confirmed = ask(text)
                if live is not None:
                    live.waited += time.monotonic() - before
                if not live or not live.active or revision == live.revision:
                    break
                # Пауза снимает вопрос. После продолжения нужно новое подтверждение.
            if not confirmed:
                log.info("Пользователь не подтвердил: %s", text)
                return False
            if live is not None:
                live.input_finished(confirmed=True)
            return True

        result = RunResult()
        for number, step in enumerate(planned, start=1):
            if live is not None and live_index is None and (
                not live.checkpoint(hands_off=step.action.name in _ON_DESKTOP)
                or not live.step(start + number)
            ):
                result.status = StepStatus.CANCELLED
                break
            if cancel is not None and cancel.is_set():
                result.status = StepStatus.CANCELLED
                break
            # Срок и отзыв доступа проверяем после паузы и между шагами одной
            # локальной команды. Разрешение действует только в исполнительном Live.
            if pending and not self.dry_run and not demonstrating and (
                required or live is None or self.policy.live_access.effective == "ask"
            ):
                if not approved():
                    for rest in planned[number - 1 :]:
                        self._journal(rest, StepStatus.CANCELLED, "не подтверждено", 0.0, context)
                    result.status = StepStatus.CANCELLED
                    break
                pending = False
                if (cancel is not None and cancel.is_set()) or (live is not None and not live.active):
                    result.status = StepStatus.CANCELLED
                    break
            if demonstrating and live is not None:
                title = live.titles[start + number - 1]
                step_result = StepResult(step.action.name, {}, StepStatus.DRY_RUN, title, 0)
                self._journal(step, StepStatus.DRY_RUN, title, 0, context)
            else:
                step_result = self._run_step(
                    step, context, ready=ready, live=live, requires_access=pending and live is not None
                )
                if live is not None and step_result.ok and step.action.name in _INPUT:
                    live.input_finished()
            result.steps.append(step_result)
            if on_step is not None:
                on_step(number, len(planned), step_result)
            if not step_result.ok:
                result.status = step_result.status
                break
        else:
            result.status = StepStatus.DRY_RUN if self.dry_run or demonstrating else StepStatus.DONE
        return result

    def _run_step(
        self, step: PlannedStep, context: dict[str, Any], *, ready: Callable[[], None] | None = None,
        live: LiveTask | None = None, requires_access: bool = False,
    ) -> StepResult:
        """Выполняет один шаг (или имитирует его в dry-run) и пишет журнал."""
        if self.dry_run:
            text = f"[dry-run] {step.describe()}"
            log.info(text)
            self._journal(step, StepStatus.DRY_RUN, text, 0.0, context)
            return StepResult(step.action.name, step.args_dict(), StepStatus.DRY_RUN, text)

        started = time.perf_counter()
        try:
            if ready is not None:
                ready()
            # Проверка окна может ждать продолжения задачи. За это время
            # пользователь мог отозвать доступ или могли истечь 30 дней.
            if requires_access and self.policy.live_access.effective == "ask":
                raise ActionError("Доступ к ПК изменился. Для этого шага нужно подтверждение")
            if live is not None and ready is None and step.action.name == "wait":
                # Для обычного инструмента и локального сценария тоже не блокируем «Стоп» на минуту.
                seconds = step.args_dict()["seconds"]
                complete = live.delay(seconds)
                text = f"Подождал {seconds:g} с" if complete else "Ожидание остановлено"
                status = StepStatus.DONE if complete else StepStatus.CANCELLED
            else:
                text = step.action.run(step.args)
                status = StepStatus.DONE
        except ActionError as exc:
            text, status = str(exc), StepStatus.FAILED
            log.warning("Действие %s не выполнено: %s", step.describe(), text)
        except Exception:
            log.exception("Ошибка в действии %s", step.describe())
            text, status = f"Не получилось выполнить {step.action.name}", StepStatus.FAILED
        duration = (time.perf_counter() - started) * 1000
        log.info("%s → %s (%.0f мс)", step.describe(), text, duration)
        self._journal(step, status, text, duration, context)
        return StepResult(step.action.name, step.args_dict(), status, text, duration)

    def _journal(
        self,
        step: PlannedStep,
        status: StepStatus,
        text: str,
        duration_ms: float,
        context: dict[str, Any],
    ) -> None:
        self.journal.write(
            source=context["source"],
            action=step.action.name,
            args=step.args_dict(),
            status=status.value,
            result=text,
            duration_ms=duration_ms,
            command_id=context["command_id"],
            phrase=context["phrase"],
            request=context["request"],
        )
