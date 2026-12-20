"""Один вызов модели — несколько шагов. Между шагами нет сетевых запросов."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from pydantic import ValidationError

from assistant.actions.executor import ActionExecutor, PlannedStep, StepStatus
from assistant.actions.input import press_hotkey, type_unicode
from assistant.actions.registry import ActionError, ArgsError, UnknownActionError
from assistant.actions.screen import Element, Rect, Screen, WindowsDesktop, choose_element
from assistant.live.desktop import Frame, Tree, changed_region, locate
from assistant.live.highlight import highlight
from assistant.live.plan import Expect, Plan, Step
from assistant.live.risk import sensitive
from assistant.live.task import LiveTask, Mode
from assistant.safety.confirm import Confirmer
from assistant.safety.policy import Verdict

_CHECK_SECONDS = 1.5


@dataclass(frozen=True)
class Outcome:
    status: StepStatus
    text: str
    finished: bool = False


def _action(step: Step) -> tuple[str, dict[str, Any]]:
    if step.kind == "wait":
        return "wait", {"seconds": step.seconds}
    if step.kind == "key":
        return "hotkey", {"keys": step.text}
    if step.kind == "type":
        return "type_text", {"text": step.text}
    if step.kind == "scroll":
        sign = 1 if step.direction in ("up", "right") else -1
        return "scroll", {"amount": sign * max(1, round(3 * step.pages))}
    if step.at:
        return "click_screen", {"x": step.at[0], "y": step.at[1], "double": step.kind == "double_click"}
    return "click_ui_element", {"text": step.label}


def _key_focus(tree: Tree, element: Element | None, step: Step) -> Element | None:
    focused = next((e for e in tree.elements if e.focused), None)
    if focused and focused.password:
        raise ActionError("Поле пароля заполняет только пользователь")
    if element and focused is not element:
        raise ActionError("Фокус ввода не на выбранном элементе")
    if step.kind == "type" and not focused:
        raise ActionError("Не удалось проверить поле ввода")
    return focused


@dataclass
class _Bound:
    frame: Frame
    step: Step
    target: Element | None
    task: LiveTask
    time_left: Callable[[], float]
    first: bool
    before: Tree | None = None
    revision: int = 0

    def retry_key(self) -> tuple[object, ...]:
        """Перенумерация элементов и другая формулировка шага не меняют его смысл."""
        step = self.step
        if step.kind in ("wait", "scroll") or self.task.mode != Mode.ACT:
            return ()
        target = self.target
        location = (target.automation_id or target.name) if target else tuple(step.at or [])
        kind = "click" if step.kind == "double_click" else step.kind
        return self.frame.window.hwnd, kind, location, step.text.casefold()

    @contextmanager
    def guide(self) -> Iterator[None]:
        if self.task.mode == Mode.GUIDE and isinstance(self.frame.desktop, WindowsDesktop):
            rect = None
            if self.target and self.before:
                rect = locate(self.before.elements, self.target).rect
            elif self.step.at:
                x, y = self.frame.point(self.step, None)
                rect = Rect(x - 12, y - 12, x + 12, y + 12)
            if rect:
                with highlight(self.frame.window, rect, self.task):
                    yield
                return
        yield

    def question(self) -> str:
        step = self.step
        place = f"«{step.label}»" if step.label else str(step.at or "")
        if step.kind == "key":
            action = f"нажать {step.text}"
        elif step.kind == "type":
            action = f"ввести текст в {place or 'активное поле'}"
        elif step.kind == "click":
            action = f"нажать {place}"
        elif step.kind == "double_click":
            action = f"дважды нажать {place}"
        else:
            action = step.title
        prefix = (
            "Не удалось проверить результат. Повторить действие? "
            if self.task.needs_retry_confirmation(self.retry_key())
            else ""
        )
        return f"{prefix}{self.frame.window.process} — {action}? {step.title}"

    def mandatory(self, planned: PlannedStep) -> bool:
        step = self.step
        if (
            step.risky
            or (step.at is not None and step.kind != "scroll")
            or self.task.needs_retry_confirmation(self.retry_key())
        ):
            return True
        # Вне текстового поля даже отдельная буква может вызвать действие программы.
        if (step.kind == "type" or (step.kind == "key" and len(step.text.strip()) == 1)) and (
            not self.target or self.target.kind not in ("Edit", "ComboBox", "Document")
        ):
            return True
        if self.target and not self.target.name and step.kind in ("click", "double_click"):
            return True
        label = f"{step.title} {step.label} {self.target.automation_id if self.target else ''}"
        return sensitive(planned.action.name, planned.args_dict(), label)

    def guard(self) -> None:
        if not self.task.permits_input(self.revision) or self.time_left() <= 0:
            raise ActionError("Ввод прерван")
        self.frame.guard()

    def prepare(self) -> None:
        """После возможного вопроса и паузы читаем цель заново, до любого ввода."""
        if not self.task.checkpoint(hands_off=True) or self.time_left() <= 0:
            raise ActionError("Ввод отменён")
        self.revision = self.task.revision
        if self.step.kind != "wait":
            self.frame.focus()
        self.before = self.frame.current()
        if self.first and self.before.window.title != self.frame.window.title:
            raise ActionError("Заголовок активного окна изменился")
        if self.step.at and changed_region(
            self.frame.region(self.step, original=True), self.frame.region(self.step)
        ):
            raise ActionError("Вид цели на снимке изменился")
        if self.step.kind != "wait":
            self.task.detect_intervention()
            self.guard()

    def perform(self, **args: Any) -> str:
        assert self.before is not None
        step, frame = self.step, self.frame
        if step.kind == "wait":
            if not self.task.delay(step.seconds, time_left=self.time_left):
                raise ActionError("Ожидание остановлено")
            return "Пауза закончилась"
        desktop = frame.desktop
        target = locate(self.before.elements, self.target) if self.target else None
        if step.kind in ("type", "key"):
            focused = _key_focus(self.before, target, step)
            if self.first and not target:
                old_focus = next((e for e in frame.seen.elements if e.focused), None)
                if old_focus != focused:
                    raise ActionError("Фокус окна изменился")
            if step.kind == "type":
                type_unicode(step.text, guard=self.guard)
            else:
                press_hotkey(step.text, guard=self.guard)
        elif step.kind == "click" and target:

            def choose(elements: list[Element]) -> Element:
                self.task.detect_intervention()
                self.guard()
                return locate(elements, target)

            if isinstance(desktop, WindowsDesktop):
                desktop.press(frame.window.hwnd, choose, guard=self.guard)
            else:
                desktop.press(frame.window.hwnd, choose)
        else:
            point = frame.point(step, target)
            if isinstance(desktop, WindowsDesktop):
                desktop.point_input(
                    frame.window.hwnd,
                    point,
                    self.guard,
                    double=step.kind == "double_click",
                    wheel=args.get("amount", 0),
                    horizontal=step.direction in ("left", "right"),
                )
            elif step.kind == "scroll":
                raise ActionError("Прокрутка недоступна на этом рабочем столе")
            else:
                self.guard()
                desktop.click(*point, "left", step.kind == "double_click")
        return step.title

    def verify(self) -> bool:
        """Проверяем именно переход. Уже видимое до клика слово не доказывает результат."""
        assert self.before is not None
        expect = self.step.expect
        if expect.kind == "none":
            return True
        deadline = time.monotonic() + _CHECK_SECONDS
        while self.task.checkpoint() and self.time_left() > 0:
            after = self.frame.current()
            if expect.kind == "tree_text":
                if after.count(expect.text) > self.before.count(expect.text):
                    return True
            elif expect.kind == "screen_change":
                if after.changes(self.before):
                    return True
            elif changed_region(self.frame.region(self.step, original=True), self.frame.region(self.step)):
                return True
            if time.monotonic() >= deadline or self.task.cancel.wait(0.09):
                break
        return False


def bind_click(screen: Screen, task: LiveTask, item: PlannedStep) -> tuple[PlannedStep, bool, str]:
    """Локальное «нажми на …» учитывает реальную подпись даже при неточном произношении."""
    frame = Frame.read(screen, vision=False)
    if not frame.available:
        raise ActionError("Нет активного окна")
    target = choose_element(frame.seen.elements, **item.args_dict())
    if not target.enabled or target.password:
        raise ActionError("Элемент недоступен")
    label = target.name or target.kind
    step = Step(
        kind="click",
        title=f"Нажать {target.spoken()}"[:160],
        element=1,
        label=label,
        expect=Expect(kind="none"),
    )
    binding = _Bound(frame, step, target, task, lambda: float("inf"), True)

    def perform(**args: Any) -> str:
        binding.prepare()
        binding.perform(**args)
        return f"Нажал {target.spoken()}"

    action = replace(item.action, func=perform, description=step.title)
    return replace(item, action=action), binding.mandatory(item), binding.question()


def run_plan(
    raw: str,
    *,
    frame: Frame,
    executor: ActionExecutor,
    task: LiveTask,
    phrase: str,
    confirmer: Confirmer | None,
    time_left: Callable[[], float],
) -> Outcome:
    """Разобрать и проверить весь пакет. Исполнять только до первой неудачной проверки."""
    try:
        plan = Plan.model_validate_json(raw)
        if not frame.available or plan.app.casefold() != frame.window.process.casefold():
            raise ActionError("План относится к другой программе")
        prepared = executor.plan(_action(step) for step in plan.steps)
        bindings = [
            _Bound(frame, step, frame.target(step), task, time_left, i == 0)
            for i, step in enumerate(plan.steps)
        ]
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        field = ".".join(str(item) for item in error["loc"])
        return Outcome(StepStatus.FAILED, f"План отклонён до ввода. {field} — {error['msg'][:180]}")
    except (ActionError, ArgsError, UnknownActionError) as exc:
        return Outcome(StepStatus.FAILED, f"План отклонён до ввода. {exc}")

    for item in prepared:
        if executor.policy.evaluate(item.action, item.args).verdict == Verdict.FORBID:
            return Outcome(StepStatus.FORBIDDEN, f"Действие {item.action.name} запрещено настройками")
    start = task.present([step.title for step in plan.steps])
    for i, (binding, planned) in enumerate(zip(bindings, prepared, strict=True), 1):
        if not task.checkpoint():
            return Outcome(StepStatus.CANCELLED, "Задача остановлена")
        if time_left() <= 0:
            return Outcome(StepStatus.FAILED, "Время задачи истекло")
        if task.mode == Mode.GUIDE:
            try:
                binding.before = frame.current()
                if binding.target:
                    locate(binding.before.elements, binding.target)
            except ActionError as exc:
                task.issue("Подсказка устарела. Проверяю экран…", attempted=False)
                return Outcome(StepStatus.FAILED, f"Подсказка {i} устарела. {exc}")
        # Сохраняем политику, схему аргументов и запись в журнале обычного действия.
        # Его реализация привязана к проверенному окну, без поиска похожей кнопки.
        bound = replace(planned, action=replace(planned.action, func=binding.perform))
        with binding.guide():
            result = executor.run(
                [bound],
                source="llm",
                request=task.request,
                phrase=phrase,
                confirmer=confirmer,
                cancel=task.cancel,
                live=task,
                live_index=start + i,
                mandatory=binding.mandatory(planned),
                question=binding.question(),
                ready=binding.prepare,
            )
        if result.status == StepStatus.CANCELLED or not task.active:
            return Outcome(StepStatus.CANCELLED, "Действие отменено")
        if not result.ok:
            task.issue("Шаг прерван. Проверяю экран…")
            return Outcome(result.status, f"Остановка на шаге {i}. {result.last_text}. Проверь экран.")
        if task.mode == Mode.PLAN or executor.dry_run:
            continue
        try:
            if not binding.verify():
                raise ActionError("Нет ожидаемого изменения")
        except ActionError as exc:
            task.issue("Результат не подтверждён. Проверяю экран…", uncertain=binding.retry_key())
            return Outcome(
                StepStatus.FAILED,
                f"Шаг {i} уже сделан, результат не подтверждён. {exc}. Не повторяй его вслепую.",
            )
    if task.mode == Mode.PLAN or executor.dry_run:
        return Outcome(StepStatus.DRY_RUN, task.summary(), True)
    if plan.done:
        return Outcome(StepStatus.DONE, plan.summary if task.mode == Mode.ACT else task.summary(), True)
    return Outcome(StepStatus.DONE, f"Пройдено шагов: {len(prepared)}. Проверь новый экран.")
