"""Конвейер обработки фразы: локальный матчер → выполнение команды → ответ.

Фразы, которые не нашлись локально (или нашлись неоднозначно), уходят агенту
нейросети. Если нейросеть выключена в конфиге, ответ — «Не знаю такой команды».
Стоп-фраза («стоп», «Джарвис, отмена») не команда: она останавливает ассистента (stop).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from assistant.actions.executor import ActionExecutor, RunResult, StepResult, StepStatus
from assistant.actions.registry import ActionError, ArgsError, Risk, UnknownActionError
from assistant.actions.screen import Element, ElementNotFound, Screen
from assistant.actions.winapi import WindowInfo
from assistant.commands.loader import Command, render_reply, substitute
from assistant.live.desktop import Frame
from assistant.live.runner import bind_click, button_series
from assistant.live.task import LiveSession, LiveTask, Mode
from assistant.llm.agent import Agent, AgentResult, AgentStatus, AgentStep
from assistant.llm.client import preload_sdk
from assistant.nlu.matcher import MatchedCommand, Matcher, MatchResult
from assistant.nlu.screen import screen_declined
from assistant.nlu.stop import is_stop_phrase
from assistant.safety.confirm import Confirmer
from assistant.tts.base import Speaker

log = logging.getLogger(__name__)

Route = Literal["local", "llm"]

STOPPED_REPLY = "Остановлено"
# Почему задача нейросети не выполнена — для Истории.
_AGENT_PROBLEMS = {
    AgentStatus.CANCELLED: "прервано",
    AgentStatus.TIMEOUT: "нейросеть не уложилась во время",
    AgentStatus.STEP_LIMIT: "слишком много шагов",
}


def new_request() -> str:
    """Id фразы в журнале: им связаны фраза и её действия."""
    return uuid.uuid4().hex[:12]


@dataclass
class CommandOutcome:
    """Результат выполнения одной найденной команды."""

    matched: MatchedCommand
    run: RunResult
    reply: str | None = None
    missing_element: bool = False


@dataclass
class PipelineResult:
    """Что произошло с фразой."""

    text: str
    route: Route
    match: MatchResult
    outcomes: list[CommandOutcome] = field(default_factory=list)
    reply: str = ""
    match_ms: float = 0.0
    total_ms: float = 0.0
    agent: AgentResult | None = None
    request: str = ""  # id фразы в журнале
    stopped: bool = False  # стоп-фраза: ассистент остановлен, команды не было

    @property
    def ok(self) -> bool:
        """Всё получилось: команды выполнены, нейросеть справилась или ассистент остановлен."""
        if self.stopped:
            return True
        if self.route == "local":
            return bool(self.outcomes) and all(outcome.run.ok for outcome in self.outcomes)
        return self.agent is not None and self.agent.ok

    @property
    def problem(self) -> str:
        """Что пошло не так ('' — всё в порядке)."""
        if self.ok:
            return ""
        if self.route == "local":
            return next((o.reply or "не получилось" for o in self.outcomes if not o.run.ok), "")
        if self.agent is None:
            return "нейросеть выключена"
        return self.agent.error or _AGENT_PROBLEMS.get(self.agent.status, self.agent.status.value)

    @property
    def handled(self) -> bool:
        """Фраза обработана: найдена команда или ответила нейросеть."""
        return self.route == "local" or (self.agent is not None and self.agent.ok)


class Pipeline:
    """Обрабатывает фразы пользователя.

    Args:
        matcher: локальный матчер команд.
        executor: исполнитель действий.
        speaker: кто произносит ответы.
        window_provider: функция, возвращающая активное окно (для условий when).
        agent: агент нейросети для сложных фраз. None — нейросеть выключена.
        screen: активное окно для нажатий в Live.
        is_app: есть ли указанное приложение или его псевдоним в локальном индексе.
    """

    def __init__(
        self,
        matcher: Matcher,
        executor: ActionExecutor,
        speaker: Speaker,
        window_provider: Callable[[], WindowInfo],
        agent: Agent | None = None,
        screen: Screen | None = None,
        is_app: Callable[[str], bool] | None = None,
    ) -> None:
        self._matcher = matcher
        self._executor = executor
        self._speaker = speaker
        self._window_provider = window_provider
        self._agent = agent
        self._cancel = threading.Event()
        self.live = LiveSession()
        self._screen = screen
        self._is_app = is_app
        # Голос и консоль могут прислать фразы одновременно — выполняем по одной.
        self._lock = threading.Lock()
        # Что ещё остановить вместе с задачей (stop): речь, прослушивание, вопрос «да/нет».
        self.on_stop: list[Callable[[], None]] = []
        self._stops = 0  # сколько раз останавливали: фраза, ждавшая очереди, после стопа не выполняется
        self.on_agent_step: Callable[[AgentStep], None] | None = None
        # Шаг локальной команды: номер, число шагов, итог (для оверлея «шаг 2 из 5»).
        self.on_command_step: Callable[[int, int, StepResult], None] | None = None

    @property
    def matcher(self) -> Matcher:
        """Матчер команд (редактор проверяет на его копии, как сработает фраза)."""
        return self._matcher

    @property
    def agent(self) -> Agent | None:
        """Агент нейросети; None — нейросеть выключена."""
        return self._agent

    def set_agent(self, agent: Agent | None) -> None:
        """Включает или выключает нейросеть без перезапуска (настройки в интерфейсе).

        Выполняющаяся задача доделывается прежним агентом: фраза читает агента один раз.
        """
        self._agent = agent

    def for_phone(self, speaker: Speaker) -> Pipeline:
        """Отдельная история и отмена. Матчер, права, журнал и очередь исполнения общие с ПК."""
        phone = Pipeline(
            self._matcher, self._executor, speaker, self._window_provider,
            screen=self._screen, is_app=self._is_app,
        )
        phone._lock = self._lock
        phone.live = LiveSession(mirror=self.live)
        return phone

    def reload_commands(self, commands: list[Command]) -> None:
        """Подменяет команды матчера, когда фраза не выполняется (файлы команд изменились)."""
        with self._lock:
            self._matcher.set_commands(commands)

    @property
    def busy(self) -> bool:
        """Выполняется фраза или команда (тем временем голосовой цикл слушает только «стоп»)."""
        return self._lock.locked()

    def cancel(self) -> None:
        """Прерывает задачу нейросети или оставшиеся шаги команды. Можно звать из любого потока."""
        self._cancel.set()

    def stop(self) -> None:
        """Останавливает ассистента: задачу нейросети, речь, прослушивание и вопрос «да/нет».

        Так работают кнопка «Стоп» на главной, Ctrl+Alt+Q и стоп-фраза. Фразы и команды, которые
        ждали очереди за остановленной задачей, тоже не выполняются. Можно звать из любого потока.
        """
        self._stops += 1
        self.cancel()
        for hook in list(self.on_stop):
            try:
                hook()
            except Exception:
                log.exception("Не удалось остановить: %r", hook)

    def is_stop(self, text: str) -> bool:
        """Фраза — «стоп»: одни стоп-слова, можно с именем («Джарвис, хватит»)."""
        return is_stop_phrase(self._matcher.normalize(text))

    def forget(self) -> None:
        """Забывает разговор с нейросетью."""
        if self._agent is not None:
            self._agent.forget()

    def begin_live(self) -> None:
        """Новый диалог с ПК или телефона, без обращения к модели до первой просьбы."""
        agent = self._agent
        if agent is not None:
            agent.forget()
            if not self._executor.dry_run:
                preload_sdk(agent.settings)

    def handle_text(
        self,
        text: str,
        source: str = "local",
        confirmer: Confirmer | None = None,
        *,
        live: bool = False,
        interrupted: threading.Event | None = None,
        interactive: bool = True,
    ) -> PipelineResult:
        """Обрабатывает фразу: ищет команду, выполняет, произносит ответ.

        Args:
            text: фраза пользователя.
            source: откуда пришла фраза (local, voice или phone).
            confirmer: как подтверждать рискованные действия для этой фразы.
            interrupted: источник уже отменил фразу до входа в конвейер.
            interactive: для однократной команды телефона оставляем прежний контекст экрана.
        """
        if self.is_stop(text):
            # Без блокировки: стоп не ждёт задачу, которую останавливает.
            log.info("«%s» — останавливаю ассистента", text)
            self.stop()
            result = self._stopped(text)
        else:
            stops = self._stops
            with self._lock:
                # Сбрасываем до проверки счётчика, чтобы не потерять «стоп» во время матчинга.
                self._cancel.clear()
                if self._stops != stops or (interrupted is not None and interrupted.is_set()):
                    log.info("«%s» не выполняю: ассистента остановили", text)
                    result = self._stopped(text)
                elif live and interactive:
                    result = self._run_live(text, source, confirmer, stops, interrupted)
                else:
                    result = self._handle(text, source, confirmer, new_request(), live=live)
        self._journal_phrase(result, source)
        return result

    def _run_live(
        self, text: str, source: str, confirmer: Confirmer | None, stops: int,
        interrupted: threading.Event | None,
    ) -> PipelineResult:
        """При уточнении прекращаем старый план и сохраняем общий порядок действий ПК и телефона."""
        original = text
        previous = ""
        without_screen = False
        while True:
            without_screen |= screen_declined(text)
            task = self.live.begin(new_request(), self._cancel, self._speaker.say)
            task.previous = previous
            try:
                result = self._handle(text, source, confirmer, task.request, live=True, task=task)
            except BaseException:
                task.finish(False)
                raise
            task.checkpoint()
            correction = task.finish(result.ok)
            if not correction:
                return result
            self._journal_phrase(result, source)
            self._cancel.clear()
            if self._stops != stops or (interrupted is not None and interrupted.is_set()):
                return self._stopped(correction)
            if self.is_stop(correction):
                self.stop()
                return self._stopped(correction)
            previous = original
            if text != original:
                previous += f"\nПредыдущее уточнение пользователя — {text}"
            if without_screen and not screen_declined(previous):
                # Отказ в одном из более ранних уточнений действует до конца этой задачи.
                previous += "\nБез экрана."
            if task.index and task.mode == Mode.ACT:
                previous += f"\nДо уточнения начато шагов — {task.index}. Проверь, что уже сделано."
            text = correction

    def _stopped(self, text: str) -> PipelineResult:
        """Итог фразы, вместо которой ассистента остановили."""
        match = MatchResult("stop", self._matcher.normalize(text))
        return PipelineResult(text, "local", match, reply=STOPPED_REPLY, request=new_request(), stopped=True)

    def run_command(
        self,
        command: Command,
        source: str = "local",
        confirmer: Confirmer | None = None,
        slots: dict[str, Any] | None = None,
        phrase: str | None = None,
    ) -> PipelineResult:
        """Выполняет команду напрямую, без поиска по фразе: сценарий, горячая клавиша, редактор.

        Args:
            slots: значения слотов (редактор берёт их из проверочной фразы).
            phrase: что записать фразой; по умолчанию — первая фраза команды.
        """
        phrase = phrase or (command.phrases[0] if command.phrases else command.id)
        matched = MatchedCommand(command, dict(slots or {}), 100.0, phrase, phrase)
        request = new_request()
        stops = self._stops
        with self._lock:
            self._cancel.clear()
            if self._stops != stops:  # пока команда ждала очереди, ассистента остановили
                result = self._stopped(phrase)
                self._journal_phrase(result, source)
                return result
            started = time.perf_counter()
            outcome = self._run_command(matched, phrase, source, confirmer, request)
            total_ms = (time.perf_counter() - started) * 1000
        if outcome.reply and stops == self._stops:
            self._speaker.say(outcome.reply)
        match = MatchResult("matched", phrase, [matched])
        result = PipelineResult(
            phrase, "local", match, [outcome], outcome.reply or "", 0.0, total_ms, request=request
        )
        self._journal_phrase(result, source)
        return result

    def _journal_phrase(self, result: PipelineResult, source: str) -> None:
        """Запись о фразе для Истории; её действия уже в журнале с тем же request."""
        if result.match.status == "empty":
            return
        self._executor.journal.write_phrase(
            request=result.request,
            phrase=result.text,
            source=source,
            route=result.route,
            commands=[outcome.matched.command.id for outcome in result.outcomes],
            reply=result.reply,
            ok=result.ok,
            duration_ms=result.total_ms,
            error=result.problem,
        )

    def _live_route(
        self, match: MatchResult, text: str, task: LiveTask | None
    ) -> Literal["local", "try_click", "try_series", "agent"]:
        """Разобрать намерение до первого действия. Сценарии пользователя оставляем локальными."""
        agent = self._agent
        if not match.matched:
            return "agent"
        if task is None or agent is None or self._screen is None:
            return "local"
        candidates = match.matches
        for found in candidates:
            command = found.command
            if (
                command.source not in ("screen.yaml", "windows.yaml", "browser.yaml")
                or command.when or command.confirm or len(command.steps) != 1
            ):
                return "local"
            name = command.steps[0].action
            if name not in (
                "open_app", "open_url", "focus_window", "web_search", "click_ui_element", "type_text"
            ):
                return "local"
            if name not in self._executor.registry:
                return "local"
            if self._executor.policy.base_risk(self._executor.registry.get(name)) is not Risk.SAFE:
                return "local"
        if not agent.can_observe(text, task.previous):
            return "local"
        key = agent.settings.active.api_key_env
        if key and not os.environ.get(key, "").strip():
            return "local"
        if (
            len(candidates) > 1 and task.mode == Mode.ACT and not task.previous and not self._executor.dry_run
            and all(
                c.command.id == "click_element" and c.score == 100 and c.command.source == "screen.yaml"
                and c.command.steps[0].action == "click_ui_element"
                and c.command.steps[0].args == {"text": "{text}"} and isinstance(c.slots.get("text"), str)
                for c in candidates
            )
        ):
            return "try_series"
        for found in candidates:
            if found.command.id == "click_element":
                # У единственной кнопки сначала ищем подпись через UI Automation.
                return "try_click" if len(candidates) == 1 and task.mode == Mode.ACT else "agent"
            if found.command.id == "web_search" and found.phrase in ("найди {query}", "поищи {query}"):
                # «Открой Telegram и найди чат» не должен запускать веб-поиск.
                return "agent"
            # «Открой первый результат» и «перейди в чат» относятся к содержимому окна.
            target = None
            if found.command.id == "open_app" and found.phrase.startswith(("открой ", "открыть ")):
                target = found.slots.get("name")
            elif found.command.id == "focus_window" and found.phrase.startswith("перейди "):
                target = found.slots.get("title")
            if target and self._is_app and not self._is_app(target):
                return "agent"
        return "local"

    def _handle(
        self, text: str, source: str, confirmer: Confirmer | None, request: str, *, live: bool,
        task: LiveTask | None = None,
    ) -> PipelineResult:
        started = time.perf_counter()
        match = self._matcher.match(text, self._window_provider())
        match_ms = (time.perf_counter() - started) * 1000
        if self._cancel.is_set():
            return self._stopped(text)

        route = self._live_route(match, text, task)
        outcomes: list[CommandOutcome] = []
        series = []
        if route == "try_series" and self._screen:
            series = button_series(self._screen, [m.slots["text"] for m in match.matches])
            # После первого действия переход к модели уже не допускается.
            route = "local" if series else "agent"
        if route != "agent":
            for index, matched in enumerate(match.matches):
                outcome = self._run_command(
                    matched, text, source, confirmer, request, task=task,
                    known=series[index] if series else None,
                )
                if route == "try_click" and outcome.missing_element:
                    # Ни клика, ни вопроса ещё не было. После отказа или ошибки ввода повторять нельзя.
                    break
                outcomes.append(outcome)
                if self._cancel.is_set() or not outcome.run.ok:
                    break
        if not outcomes:
            if self._cancel.is_set():
                return self._stopped(text)
            reason = "задача в окне" if match.matched else match.reason or match.status
            log.info("«%s» — маршрут LLM (%s)", text, reason)
            if match.status == "empty":
                return PipelineResult(text, "llm", match, match_ms=match_ms, request=request)
            llm_agent = self._agent
            agent = None
            if llm_agent is None:
                reply = "Не знаю такой команды"
                self._speaker.say(reply)
            else:
                agent = llm_agent.run(
                    text,
                    confirmer=confirmer,
                    cancel=self._cancel,
                    on_step=self.on_agent_step,
                    live=live,
                    request=request,
                    **({"task": task} if task is not None else {}),
                    **({"missing_target": True} if route == "try_click" else {}),
                )
                reply = agent.text
                if agent.status is AgentStatus.CANCELLED and not reply:
                    reply = STOPPED_REPLY
            total_ms = (time.perf_counter() - started) * 1000
            return PipelineResult(
                text,
                "llm",
                match,
                reply=reply,
                match_ms=match_ms,
                total_ms=total_ms,
                agent=agent,
                request=request,
            )

        reply = " ".join(o.reply for o in outcomes if o.reply)
        if task is not None and task.mode != Mode.ACT and outcomes and all(o.run.ok for o in outcomes):
            reply = task.summary()
        total_ms = (time.perf_counter() - started) * 1000
        log.info("Задержки: матчинг %.0f мс, текст → результат %.0f мс", match_ms, total_ms)
        if reply and not self._cancel.is_set() and (task is None or task.checkpoint()):
            self._speaker.say(reply)
        return PipelineResult(text, "local", match, outcomes, reply, match_ms, total_ms, request=request)

    def _run_command(
        self, matched: MatchedCommand, phrase: str, source: str, confirmer: Confirmer | None, request: str,
        *, task: LiveTask | None = None, known: tuple[Frame, Element] | None = None,
    ) -> CommandOutcome:
        """Подставляет слоты в шаги команды и выполняет их."""
        command = matched.command
        try:
            planned = self._executor.plan(
                (step.action, substitute(step.args, matched.slots)) for step in command.steps
            )
            mandatory = False
            question = f"Выполнить «{matched.text}»?"
            if task and self._screen and not self._executor.dry_run and task.mode == Mode.ACT:
                for i, item in enumerate(planned):
                    if item.action.name == "click_ui_element":
                        planned[i], ask, prompt = bind_click(
                            self._screen, task, item, policy=self._executor.policy, known=known,
                        )
                        if ask:
                            mandatory = True
                            question += " " + prompt
        except (ActionError, ArgsError, UnknownActionError) as exc:
            log.warning("Команда %s: %s", command.id, exc)
            return CommandOutcome(
                matched, RunResult([], StepStatus.FAILED), f"Не могу выполнить: {exc}",
                missing_element=isinstance(exc, ElementNotFound),
            )

        run = self._executor.run(
            planned,
            source=source,
            command_id=command.id,
            phrase=phrase,
            require_confirm=command.confirm,
            question=question,
            mandatory=mandatory,
            confirmer=confirmer,
            on_step=self.on_command_step,
            request=request,
            cancel=self._cancel,
            live=task,
        )
        if run.status is StepStatus.CANCELLED:
            reply: str | None = "Отменено"
        elif not run.ok:
            reply = run.last_text or "Не получилось"
        elif command.reply:
            reply = render_reply(command.reply, matched.slots, run.last_text)
        else:
            reply = None
        return CommandOutcome(matched, run, reply)
