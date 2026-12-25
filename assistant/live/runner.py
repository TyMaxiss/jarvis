"""Один вызов модели — несколько шагов. Между шагами нет сетевых запросов."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from pydantic import ValidationError

from assistant.actions.executor import ActionExecutor, PlannedStep, StepStatus
from assistant.actions.input import parse_hotkey, press_hotkey, type_unicode
from assistant.actions.registry import ActionError, ArgsError, UnknownActionError
from assistant.actions.screen import INTERACTIVE, Element, Rect, Screen, WindowsDesktop, choose_element
from assistant.live.desktop import CheckedTree, Frame, Tree, changed_region, locate
from assistant.live.highlight import highlight
from assistant.live.plan import MAX_STEPS, Expect, Plan, Step
from assistant.live.risk import power_question, risky_click_title, risky_target
from assistant.live.task import LiveTask, Mode, RetryKey
from assistant.safety.confirm import Confirmer
from assistant.safety.policy import Decision, SafetyPolicy, Verdict, shell_rule

log = logging.getLogger(__name__)

_CHECK_SECONDS = 1.5
_TEXT_FIELDS = {"Edit", "ComboBox", "Document"}
_TERMINALS = {
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "conhost.exe",
    "openconsole.exe",
}


@dataclass(frozen=True)
class Outcome:
    status: StepStatus
    text: str
    finished: bool = False
    checked: CheckedTree | None = None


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


def _text_input(step: Step) -> bool:
    return step.kind == "type" or (step.kind == "key" and len(step.text.strip()) == 1)


def _key_focus(tree: Tree, element: Element | None, step: Step) -> Element | None:
    focused = next((e for e in tree.elements if e.focused), None)
    if focused and focused.password:
        raise ActionError("Поле пароля заполняет только пользователь")
    if element and focused is not element:
        raise ActionError("Фокус ввода не на выбранном элементе")
    # Без номера модель может продолжить ввод после нажатия на поле. Проверяем
    # реальный фокус в момент ввода, когда предыдущий шаг уже выполнен.
    if (
        not element
        and _text_input(step)
        and (not focused or not focused.enabled or focused.kind not in _TEXT_FIELDS)
    ):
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
    policy: SafetyPolicy | None = None
    before: Tree | None = None
    after: CheckedTree | None = None
    revealed: CheckedTree | None = None
    expected_state: str = ""
    granted: bool = False
    revision: int = 0

    @cached_property
    def point_controls(self) -> tuple[Element, ...]:
        if not self.step.at or self.step.kind == "scroll":
            return ()
        return self.frame.seen.controls_at(self.frame.point(self.step, None))

    @cached_property
    def retry_keys(self) -> tuple[RetryKey, ...]:
        """Перенумерация элементов и другая формулировка шага не меняют его смысл."""
        step = self.step
        if step.kind in ("wait", "scroll") or self.task.mode != Mode.ACT:
            return ()
        # Модель может заменить кнопку координатами или повторить клик на том же
        # месте, когда после обновления экрана у кнопки уже другое имя.
        locations: list[object] = [
            (self.target.automation_id or self.target.name) if self.target else tuple(step.at or ())
        ]
        locations.extend(e.automation_id or e.name for e in self.point_controls if e.kind in INTERACTIVE)
        kind = "click" if step.kind == "double_click" else step.kind
        return tuple((self.frame.window.hwnd, kind, place, step.text.casefold()) for place in locations)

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
        # В вопросе должна быть видна опасная кнопка под точкой даже при неверном title.
        for control in self.point_controls:
            if not control.password and risky_target(control):
                place = f"«{control.name or control.automation_id}» {place}"
                break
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
            if self.task.needs_retry_confirmation(self.retry_keys)
            else ""
        )
        return f"{prefix}{self.frame.window.process} — {action}? {step.title}"

    def mandatory(self) -> bool:
        if self.step.risky or self.task.needs_retry_confirmation(self.retry_keys):
            return True
        # Вне поля даже буква может выполнить команду. Если номер не задан,
        # _key_focus разрешит ввод только в проверенное поле.
        return _text_input(self.step) and self.target is not None and self.target.kind not in _TEXT_FIELDS

    @cached_property
    def terminal_decision(self) -> Decision | None:
        if self.step.kind == "type" and self.frame.window.process.casefold() in _TERMINALS:
            return shell_rule(self.step.text, live=True)
        return None

    @cached_property
    def power_prompt(self) -> str:
        """Проверяем действие Windows, даже когда в плане оно названо «Далее»."""
        step = self.step
        if self.terminal_decision:
            return self.terminal_decision.required_question
        if step.kind == "key" and parse_hotkey(step.text)[-1] in (0x0D, 0x20):
            controls = tuple(e for e in self.frame.seen.elements if e.focused)
        elif step.kind in ("click", "double_click"):
            controls = self.point_controls
        else:
            return ""
        if self.target:
            controls = (self.target,)
        for control in controls:
            if control.kind != "Edit" and (prompt := power_question(control.name, control.automation_id)):
                return prompt
        return power_question(step.title)

    def click_risk(self) -> bool | None:
        if self.step.kind not in ("click", "double_click"):
            return None
        if self.target:
            if self.target.kind == "Edit":
                return False
            if not self.target.name and not self.target.automation_id:
                return True
            return risky_target(self.target) or risky_click_title(self.step.title)
        if any(risky_target(e) for e in self.point_controls):
            return True
        controls = [e for e in self.point_controls if e.kind in INTERACTIVE]
        if len(controls) == 1 and controls[0].kind == "Edit":
            return False
        return not any(e.name or e.automation_id for e in controls) or risky_click_title(self.step.title)

    def guard(self) -> None:
        if not self.task.permits_input(self.revision) or self.time_left() <= 0:
            raise ActionError("Ввод прерван")
        if self.granted and self.policy and self.policy.live_access.effective == "ask":
            raise ActionError("Доступ к ПК изменился во время проверки окна")
        self.frame.guard()

    def prepare(self) -> None:
        """После возможного вопроса и паузы читаем цель заново, до любого ввода."""
        if not self.task.checkpoint(hands_off=True) or self.time_left() <= 0:
            raise ActionError("Ввод отменён")
        self.revision = self.task.revision
        self.granted = bool(self.policy and self.policy.live_access.effective != "ask")
        if self.step.kind != "wait":
            self.frame.focus()
        if self.step.kind == "click" and self.target:
            # press всё равно получает свежие элементы вместе с их объектами COM.
            # Проверим цель и запомним состояние до клика в этом же обходе.
            self.guard()
            return
        self.before = self._before_input()
        if (self.first or self.step.at) and self.before.window.title != self.frame.window.title:
            raise ActionError("Заголовок активного окна изменился")
        if self.step.at:
            if self.step.kind != "scroll":
                point = self.frame.point(self.step, None)
                controls = self.before.controls_at(point)
                if controls != self.point_controls:
                    raise ActionError("Элемент под точкой изменился")
                if any(e.password or (e.kind in INTERACTIVE and not e.enabled) for e in controls):
                    raise ActionError("Элемент под точкой недоступен")
            if changed_region(self.frame.region(self.step, original=True), self.frame.region(self.step)):
                raise ActionError("Вид цели на снимке изменился")
        if self.step.kind != "wait":
            self.task.detect_intervention()
            self.guard()

    def _before_input(self) -> Tree:
        """Состояние одной цели достаточно лишь там, где не сравниваются два дерева."""
        desktop, step = self.frame.desktop, self.step
        if isinstance(desktop, WindowsDesktop) and step.expect.kind == "none" and not step.at:
            current = None
            if step.kind in ("key", "type"):
                current = desktop.live_focus(self.frame.window.hwnd)
            elif self.target and step.kind in ("double_click", "scroll"):
                current = desktop.live_state(self.frame.window.hwnd, self.target)
            if current and self.target:
                if replace(current, focused=self.target.focused) != self.target:
                    return self.frame.current()
                locate(self.frame.seen.elements, self.target)
            if current and (self.target or current.kind in _TEXT_FIELDS):
                return self.frame.current([current])
        return self.frame.current()

    def _press(self, target: Element) -> None:
        def choose(elements: list[Element]) -> Element:
            self.task.detect_intervention()
            self.guard()
            self.before = self.frame.current(elements)
            title = self.frame.window.title if self.first else None
            if self.revealed:
                title = self.revealed.tree.window.title
            if title is not None and self.before.window.title != title:
                raise ActionError("Заголовок активного окна изменился")
            if self.step.follows_text:
                self.before.unique_control(self.step.label)
            return locate(elements, target)

        desktop = self.frame.desktop
        if isinstance(desktop, WindowsDesktop):
            desktop.press(
                self.frame.window.hwnd, choose, guard=self.guard, target=self._probe_target(target),
            )
        else:
            desktop.press(self.frame.window.hwnd, choose)

    def _probe_target(self, target: Element) -> Element | None:
        if self.step.expect.kind != "none" and not self.expected_state:
            return None  # Для сравнения всего окна нужна полная исходная картина.
        if self.step.element:
            return locate(self.frame.seen.elements, target)
        # Уникальность только что появившейся кнопки доказана полным обходом на прошлом шаге.
        # Перепроверить её по месту и идентификатору можно только при немедленном переходе.
        # Пауза, вопрос, слабая привязка или потенциальный риск требуют нового обхода.
        if (
            self.revealed and self.revealed.fresh(self.revision) and self.task.mode == Mode.ACT
            and (target.native_hwnd or target.automation_id)
            and not self.mandatory() and not self.click_risk() and not self.power_prompt
        ):
            return target
        return None

    def state_goal(self) -> str:
        """Для точного перехода флажка проверяем его самого, а не совпадение где-то в окне."""
        target = self.target
        expect = self.step.expect
        if (
            self.step.kind != "click" or expect.kind != "tree_text" or not target
            or target.kind != "CheckBox" or not target.name or not target.state
            or not isinstance(self.frame.desktop, WindowsDesktop)
        ):
            return ""
        goal = expect.text.strip().casefold()
        for state in ("вкл", "выкл", "частично"):
            if state != target.state and f"{target.name} {state}".casefold() == goal:
                return state
        return ""

    def _state_changed(self, revision: int) -> bool:
        desktop, target = self.frame.desktop, self.target
        assert target and isinstance(desktop, WindowsDesktop)
        current = desktop.live_state(self.frame.window.hwnd, target)
        if current:
            # Сверяем окно, но не отдаём частичный результат модели как весь кадр.
            self.frame.current_window()
            self.after = None
            return current.state == self.expected_state
        after = self.frame.current()
        self.after = CheckedTree(after, revision)
        try:
            locate(after.elements, replace(target, state=self.expected_state))
        except ActionError:
            return False
        return True

    def _control_changed(self) -> bool:
        """Смена фокуса или состояния этой цели уже доказывает изменение дерева."""
        desktop = self.frame.desktop
        if not self.before or not self.target or not isinstance(desktop, WindowsDesktop):
            return False
        if self.step.kind != "click" or self.target.kind not in {
            "CheckBox", "RadioButton", "TabItem", "TreeItem", "ListItem", "Edit", "ComboBox",
        }:
            return False
        before = locate(self.before.elements, self.target)
        current = desktop.live_state(self.frame.window.hwnd, before)
        if current and (
            current.focused != before.focused or (current.state and current.state != before.state)
        ):
            self.frame.current_window()
            return True
        return False

    def perform(self, **args: Any) -> str:
        if self.step.kind == "click" and self.target:
            self._press(self.target)
            return self.step.title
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
            if (
                step.kind == "key"
                and focused
                and focused.kind != "Edit"
                and not target
                and parse_hotkey(step.text)[-1] in (0x0D, 0x20)
            ):
                prompt = power_question(focused.name, focused.automation_id)
                if prompt and prompt != self.power_prompt:
                    raise ActionError("Фокус перешёл на кнопку питания. Нужен свежий экран")
            if step.kind == "type":
                type_unicode(step.text, guard=self.guard)
            else:
                press_hotkey(step.text, guard=self.guard)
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

    def verify(self, *, new_control: bool = False, last: bool = False) -> bool:
        """Проверяем именно переход. Уже видимое до клика слово не доказывает результат."""
        assert self.before is not None
        expect = self.step.expect
        if expect.kind == "none":
            return True
        count = self.before.count(expect.text) if expect.kind == "tree_text" else 0
        deadline = time.monotonic() + _CHECK_SECONDS
        original = self.frame.region(self.step, original=True) if expect.kind == "region_change" else None
        # В конце плана всё равно нужен весь кадр для следующего запроса модели.
        probe = expect.kind == "screen_change" and not last
        # Для быстрой перерисовки начинаем с короткой проверки. Медленные окна
        # опрашиваем реже, оставляя тот же общий лимит и возможность остановки.
        interval = 0.025
        while self.task.checkpoint() and self.time_left() > 0:
            revision = self.task.revision
            if original is not None:
                # Проверяем пиксели, а не перечитываем все элементы на каждом кадре.
                self.frame.current_window()
                region = self.frame.region(self.step)
                self.frame.current_window()
                if changed_region(original, region):
                    return True
            elif self.expected_state:
                if self._state_changed(revision):
                    return True
            else:
                if probe:
                    if self._control_changed():
                        return True
                    probe = False  # дальше проверяем обычные изменения во всём окне
                after = self.frame.current()
                self.after = CheckedTree(after, revision)
                if expect.kind == "tree_text":
                    # Введённое слово может появиться раньше кнопки с результатом поиска.
                    if (
                        after.count(expect.text) > count
                        and (not new_control or after.controls_named(expect.text))
                    ):
                        return True
                elif expect.kind == "screen_change" and after.changes(self.before):
                    return True
            remaining = min(deadline - time.monotonic(), self.time_left())
            if remaining <= 0 or self.task.cancel.wait(min(interval, remaining)):
                break
            interval = min(0.12, interval * 2)
        return False


def button_series(screen: Screen, labels: list[str]) -> list[tuple[Frame, Element]]:
    """«Нажми на А, затем нажми на Б». До первого клика должны совпасть все подписи."""
    names = [label.strip().casefold() for label in labels]
    if not 2 <= len(names) <= MAX_STEPS or len(set(names)) != len(names):
        return []
    try:
        frame = Frame.read(screen, vision=False, require_complete=True)
    except (ActionError, OSError):
        return []
    if not frame.available:
        return []
    series = []
    for name in names:
        matches = [
            e for e in frame.seen.elements
            if e.kind in INTERACTIVE and not e.rect.empty and e.name.strip().casefold() == name
        ]
        if len(matches) != 1:
            return []
        target = matches[0]
        if (
            not name or name.endswith(("…", "...")) or not target.enabled or target.password
            or target.kind not in {"Button", "TabItem", "RadioButton", "CheckBox"} or risky_target(target)
        ):
            return []
        series.append((frame, target))
    return series


def bind_click(
    screen: Screen, task: LiveTask, item: PlannedStep, *, policy: SafetyPolicy | None = None,
    known: tuple[Frame, Element] | None = None,
) -> tuple[PlannedStep, bool, str]:
    """Локальное «нажми на …» учитывает реальную подпись даже при неточном произношении."""
    if known:
        frame, target = known
    else:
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
    binding = _Bound(frame, step, target, task, lambda: float("inf"), True, policy)

    def perform(**args: Any) -> str:
        binding.prepare()
        binding.perform(**args)
        return f"Нажал {target.spoken()}"

    action = replace(item.action, func=perform, description=step.title)
    bound = replace(
        item, action=action, live_click_risk=binding.click_risk(), live_power_question=binding.power_prompt
    )
    return bound, bound.sensitive_in_live() or binding.mandatory(), binding.question()


def adjacent_clicks(frame: Frame, calls: list[str]) -> bool:
    """Модель иногда возвращает по run_plan на кнопку в одном ответе.

    Разрешаем только разные, уже видимые, однозначные кнопки одного окна.
    Каждый вызов всё равно пройдёт обычный run_plan с проверкой заголовка,
    прав и свежей цели. После первого сбоя остальные вызовы будут отложены.
    """
    if not 2 <= len(calls) <= MAX_STEPS:
        return False
    seen: set[int] = set()
    try:
        for i, raw in enumerate(calls):
            plan = Plan.model_validate_json(raw)
            if plan.app.casefold() != frame.window.process.casefold() or len(plan.steps) != 1:
                return False
            step = plan.steps[0]
            if (
                step.kind != "click" or not step.element or step.element in seen or step.risky
                or (i < len(calls) - 1 and (plan.done or step.expect.kind != "none"))
            ):
                return False
            target = frame.target(step)
            if (
                not target or target.kind not in INTERACTIVE
                or frame.seen.unique_control(step.label) is not target
                or risky_target(target) or risky_click_title(step.title) or power_question(step.title)
            ):
                return False
            seen.add(step.element)
    except (ValidationError, ActionError):
        return False
    return True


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
            _Bound(frame, step, frame.target(step), task, time_left, i == 0, executor.policy)
            for i, step in enumerate(plan.steps)
        ]
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        field = ".".join(str(item) for item in error["loc"])
        reason = error["msg"].removeprefix("Value error, ")[:180]
        detail = f"{field} — {reason}" if field else reason
        return Outcome(StepStatus.FAILED, f"План отклонён до ввода. {detail}")
    except (ActionError, ArgsError, UnknownActionError) as exc:
        return Outcome(StepStatus.FAILED, f"План отклонён до ввода. {exc}")

    for item, binding in zip(prepared, bindings, strict=True):
        terminal = binding.terminal_decision
        if terminal and terminal.verdict == Verdict.FORBID:
            return Outcome(StepStatus.FORBIDDEN, f"Ввод команды запрещён. {terminal.reason}")
        if executor.policy.evaluate(item.action, item.args).verdict == Verdict.FORBID:
            return Outcome(StepStatus.FORBIDDEN, f"Действие {item.action.name} запрещено настройками")
    start = task.present([step.title for step in plan.steps])
    log.info("План Live, шагов %d, первый шаг %d", len(bindings), start + 1)
    for i, (binding, planned) in enumerate(zip(bindings, prepared, strict=True), 1):
        if not task.checkpoint():
            return Outcome(StepStatus.CANCELLED, "Задача остановлена")
        if time_left() <= 0:
            return Outcome(StepStatus.FAILED, "Время задачи истекло")
        if binding.step.follows_text and task.mode != Mode.PLAN and not executor.dry_run:
            # Цель можно связать только теперь, до вычисления риска и вопроса о разрешении.
            previous = bindings[i - 2]
            try:
                if previous.after is None or previous.before is None:
                    raise ActionError("Нет проверенного результата предыдущего шага")
                if previous.before.controls_named(binding.step.label):
                    raise ActionError("Эта кнопка была видна ещё до предыдущего шага")
                binding.revealed = previous.after
                binding.target = previous.after.tree.unique_control(binding.step.label)
            except ActionError as exc:
                task.issue("Уточняю цель на экране…", attempted=False)
                return Outcome(StepStatus.FAILED, f"Шаг {i} ещё не начат. {exc}")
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
        bound = replace(
            planned,
            action=replace(planned.action, func=binding.perform),
            live_click_risk=binding.click_risk(),
            live_power_question=binding.power_prompt,
        )
        new_control = i < len(bindings) and bindings[i].step.follows_text
        if not new_control:
            binding.expected_state = binding.state_goal()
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
                mandatory=binding.mandatory(),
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
        check_start = time.monotonic()
        waited = task.waited
        try:
            if not binding.verify(new_control=new_control, last=i == len(bindings)):
                raise ActionError("Нет ожидаемого изменения")
        except ActionError as exc:
            task.issue("Результат не подтверждён. Проверяю экран…", uncertain=binding.retry_keys)
            return Outcome(
                StepStatus.FAILED,
                f"Шаг {i} уже сделан, результат не подтверждён. {exc}. Не повторяй его вслепую.",
            )
        finally:
            elapsed = time.monotonic() - check_start - (task.waited - waited)
            if elapsed >= 0.2:
                # Только длительность. Подпись элемента и содержимое окна могут быть личными.
                log.info("Проверка Live: шаг %d, ожидание результата %.0f мс", start + i, elapsed * 1000)
    if task.mode == Mode.PLAN or executor.dry_run:
        return Outcome(StepStatus.DRY_RUN, task.summary(), True)
    if plan.done:
        return Outcome(StepStatus.DONE, plan.summary if task.mode == Mode.ACT else task.summary(), True)
    return Outcome(
        StepStatus.DONE, f"Пройдено шагов: {len(prepared)}. Проверь новый экран.", checked=bindings[-1].after,
    )
