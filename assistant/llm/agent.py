"""Агент: нейросеть вызывает инструменты из реестра, пока не ответит текстом.

Один запуск — одна просьба пользователя: не больше max_steps обращений к нейросети
и не дольше timeout секунд. Инструменты выполняются через ActionExecutor, поэтому
действуют та же политика безопасности, подтверждения, dry-run и журнал (source="llm").
Запрещённое действие не выполняется, а модель получает отказ текстом.

Ответ озвучивается по мере получения, начиная с первого законченного предложения.
Разговор помнится: последние history обменов; после reset_after секунд тишины он забывается.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from assistant.actions.executor import ActionExecutor, PlannedStep, StepStatus
from assistant.actions.registry import ArgsError, Risk, UnknownActionError
from assistant.actions.screen import Screen
from assistant.actions.winapi import WindowInfo
from assistant.config import LlmConfig
from assistant.live.desktop import CheckedTree, Frame
from assistant.live.observe import Refresh, ScreenReply, observe, refresh_tool, visual_request, with_screen
from assistant.live.plan import CONTROL_TOOLS, PROMPT, plan_tool
from assistant.live.risk import NAVIGATION_TOOLS
from assistant.live.runner import adjacent_clicks, run_plan
from assistant.live.task import LiveTask, Mode
from assistant.llm import opencode
from assistant.llm.client import ChatClient, LlmCancelled, LlmError, create_client
from assistant.llm.prompts import build_context, build_system_prompt
from assistant.nlu.screen import screen_declined, screen_requested
from assistant.safety.confirm import Confirmer
from assistant.tts.base import Speaker

log = logging.getLogger(__name__)

UNAVAILABLE = LlmError.spoken
_TIMEOUT_REPLY = "Не успел выполнить задачу вовремя."
_STEP_LIMIT_REPLY = "Задача оказалась слишком длинной, я остановился."
_CANCELLED_TOOL = "Отменено пользователем"
_DEFERRED_TOOL = "Действие не начиналось. Проверь новый экран и продолжи задачу с учётом уже сделанного."
# Ответ модели и так озвучивается: отдельный инструмент «сказать» ей не нужен.
# Массовое закрытие доступно по явной локальной команде, без догадок модели.
_HIDDEN_TOOLS = ("say", "close_all_apps")
_SCREEN_TOOLS = ("describe_screen", "get_active_window", "click_screen")
_SENTENCE_END = re.compile(r"[.!?…]+[»\")]*\s+")
# Исходы шага, о которых модели сообщается как об ошибке (Claude: tool_result с is_error).
_FAILED_STEPS = frozenset({"error", "failed", "forbidden"})


class AgentStatus(StrEnum):
    """Чем закончилась задача."""

    DONE = "done"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    STEP_LIMIT = "step_limit"
    ERROR = "error"


@dataclass(frozen=True)
class AgentStep:
    """Вызов инструмента и его результат."""

    number: int
    action: str
    args: dict[str, Any]
    status: str
    text: str

    def describe(self) -> str:
        """Запись вида open_app(name='Telegram') → Открываю Telegram."""
        values = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.action}({values}) → {self.text}"


@dataclass
class AgentResult:
    """Что сделал агент."""

    text: str = ""
    status: AgentStatus = AgentStatus.DONE
    steps: list[AgentStep] = field(default_factory=list)
    error: str = ""  # почему нейросеть недоступна
    requests: int = 0
    llm_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def ok(self) -> bool:
        """Нейросеть ответила."""
        return self.status is AgentStatus.DONE


class SentenceStreamer:
    """Собирает кусочки текста и отдаёт законченные предложения.

    Args:
        emit: что сделать с готовым предложением (произнести).
    """

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._buffer = ""

    def feed(self, piece: str) -> None:
        """Добавляет кусочек; каждое законченное предложение сразу отдаётся."""
        self._buffer += piece
        while match := _SENTENCE_END.search(self._buffer):
            sentence, self._buffer = self._buffer[: match.end()].strip(), self._buffer[match.end() :]
            if sentence:
                self._emit(sentence)

    def flush(self) -> None:
        """Отдаёт остаток (последнее предложение без пробела после точки)."""
        rest, self._buffer = self._buffer.strip(), ""
        if rest:
            self._emit(rest)


def confirm_question(step: PlannedStep) -> str:
    """Вопрос перед рискованным действием: что и с чем будет сделано."""
    shown = "; ".join(str(v) for v in step.args_dict().values() if v not in (None, "", False))
    return f"{step.action.description}{f' ({shown})' if shown else ''}?"


class Agent:
    """Выполняет просьбы, которых нет среди локальных команд.

    Args:
        settings: раздел llm конфига.
        executor: исполнитель действий (политика, подтверждение, журнал, dry-run).
        speaker: кто произносит ответ.
        name: имя ассистента (для промпта).
        client_factory: создаёт клиента нейросети; по умолчанию — по профилю (create_client).
        window_provider: активное окно (для контекста в сообщении пользователя).
        clock: монотонные часы (подменяются в тестах).
        now: текущие дата и время (для промпта).
        attachments: снимок экрана (JPEG), который оставил последний инструмент (describe_screen);
            модели, которые принимают картинки (vision в профиле), получают его вместе с результатом.
        snapshot: свежие данные активного монитора для первого запроса реплики.
    """

    def __init__(
        self,
        settings: LlmConfig,
        executor: ActionExecutor,
        speaker: Speaker,
        *,
        name: str = "джарвис",
        client_factory: Callable[[], ChatClient] | None = None,
        window_provider: Callable[[], WindowInfo] | None = None,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = datetime.now,
        attachments: Callable[[], bytes | None] | None = None,
        snapshot: Callable[[bool], tuple[str, bytes | None]] | None = None,
        screen: Screen | None = None,
    ) -> None:
        self._settings = settings
        self._executor = executor
        self._speaker = speaker
        self._name = name
        self._client_factory = client_factory or (lambda: create_client(self._settings))
        self._client: ChatClient | None = None
        self._window_provider = window_provider
        self._clock = clock
        self._now = now
        self._attachments = attachments
        self._snapshot = snapshot if snapshot is not None or screen is None else screen.snapshot
        self._screen = screen
        self._history: list[list[dict[str, Any]]] = []
        self._live = False
        self._last_activity: float | None = None

    def describe(self) -> str:
        """Профиль и модель («deepseek: deepseek-flash»)."""
        return f"{self._settings.profile}: {self._settings.active.model}"

    def forget(self) -> None:
        """Забывает разговор."""
        self._history.clear()
        if self._settings.active.base_url.rstrip("/") in opencode.CATALOGS:
            self._client = None  # следующий разговор получит новый x-opencode-session

    def reconfigure(self, settings: LlmConfig) -> None:
        """Новые настройки нейросети (сменили профиль, модель или ключ в интерфейсе).

        Клиент создаётся заново при следующей просьбе, разговор забывается: в нём могут
        быть данные в формате прежнего провайдера.
        """
        previous, self._settings = self._settings, settings
        if settings.only_screen_changed(previous):
            # Снимка и исходного описания в истории нет. Не теряем нить разговора в Live.
            return
        self._client = None
        self.forget()

    @property
    def settings(self) -> LlmConfig:
        """Текущий раздел llm."""
        return self._settings

    def run(
        self,
        text: str,
        *,
        confirmer: Confirmer | None = None,
        cancel: threading.Event | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
        live: bool = False,
        request: str | None = None,
        task: LiveTask | None = None,
        missing_target: bool = False,
    ) -> AgentResult:
        """Выполняет просьбу пользователя.

        Args:
            text: фраза пользователя.
            confirmer: как подтверждать рискованные действия.
            cancel: если установлено — задача прерывается.
            on_step: вызывается после каждого выполненного инструмента.
            live: режим коротких устных ответов с отдельной историей.
            request: id фразы для журнала: по нему История связывает фразу и действия.
            task: управление текущей задачей Live на ПК или телефоне.
            missing_target: локальный поиск кнопки в окне уже не дал результата.
        """
        cancel = task.cancel if task else cancel or threading.Event()
        started = self._clock()
        deadline = started + self._settings.timeout
        if self._last_activity is not None and started - self._last_activity > self._settings.reset_after:
            self.forget()
        if live != self._live:
            self.forget()
            self._live = live
        settings = self._settings
        result = AgentResult()

        def proceed() -> bool:
            return not cancel.is_set() and (task is None or task.checkpoint())

        def speak(sentence: str) -> None:
            if not proceed() or self._settings is not settings:
                return
            if check is None or check.can_say(sentence):
                self._say(result, sentence)

        streamer = SentenceStreamer(speak)
        now = self._now()
        user = {"role": "user", "content": f"{build_context(now)}\n{text}"}
        exchange: list[dict[str, Any]] = [user]
        try:
            client = self._get_client()
        except LlmError as exc:
            return self._unavailable(result, exc, started)
        planning = live and task is not None and self._screen is not None
        system = build_system_prompt(self._name, planning=planning)
        current = user
        frame: Frame | None = None
        previous = task.previous if task else ""
        live_screen = planning and self.can_observe(text, previous)
        allow_image = live_screen and settings.active.vision and settings.live_view != "tree"
        adaptive = allow_image and settings.live_view == "auto"
        next_view = Refresh(image=adaptive and (missing_target or visual_request(text)))
        checked: CheckedTree | None = None
        screen_ms = 0.0
        pictures = 0
        if planning and task:
            # В Live прямой ввод и describe_screen заменены планом и чтением связанного с ним окна.
            hidden = (*_HIDDEN_TOOLS, *_SCREEN_TOOLS, *CONTROL_TOOLS)
            tools = self._executor.registry.tools(exclude=hidden)
            if live_screen:
                tools.append(refresh_tool(allow_image=allow_image))
            if previous:
                current = {**user, "content": (
                    f"[Исходная задача, в которой могли пройти отдельные шаги]\n{previous}\n"
                    f"[Уточнение. Учти уже сделанное и продолжи с нового состояния]\n{user['content']}"
                )}
            system += PROMPT if live_screen else "\nПоказ экрана для этой задачи выключен."
            if adaptive:
                system += (
                    "\nСначала используй элементы окна. Только если цель нельзя определить по элементам, "
                    "вызови refresh_screen(image=true) для снимка. Не запрашивай картинку для проверки "
                    "того, что уже видно в списке."
                )
            elif live_screen and not allow_image:
                system += "\nДоступны только элементы окна. Снимков и нажатий по точке нет."
            system += {
                Mode.ACT: "\nВыполняй шаги. Для нового окна нужен новый план.",
                Mode.PLAN: "\nТолько покажи план. Перечисли все шаги за один ответ. Ничего не выполняй.",
                Mode.GUIDE: "\nПользователь делает каждый шаг сам. Давай ему короткие понятные указания.",
            }[task.mode]

        def time_left() -> float:
            return deadline + (task.waited if task else 0) - self._clock()

        if live:
            system += "\nЭто устный диалог. Отвечай сразу, короткими фразами."

        def still_allowed() -> bool:
            return self._settings is settings and self.can_observe(text, previous)

        retried_screen = False
        for _ in range(settings.max_steps):
            if not proceed() or self._settings is not settings:
                result.status = AgentStatus.CANCELLED
                break
            if live_screen and task and self._screen:
                # Только перед следующим запросом модели. Внутри run_plan все проверки локальные.
                before_view = self._clock()
                waited = task.waited
                frame = observe(
                    self._screen, task, vision=allow_image, adaptive=adaptive, view=next_view,
                    after_action=bool(result.requests), allowed=still_allowed,
                    time_left=time_left, checked=checked,
                )
                checked = None
                screen_ms += max(0, self._clock() - before_view - (task.waited - waited)) * 1000
                next_view = Refresh()
            elif not planning and not result.requests:
                current, hidden = self._turn_context(text, user, now, live, cancel)
                tools = self._executor.registry.tools(exclude=hidden)
            if not proceed() or self._settings is not settings or (live_screen and not still_allowed()):
                result.status = AgentStatus.CANCELLED
                break
            remaining = time_left()
            if remaining <= 0:
                self._finish(result, AgentStatus.TIMEOUT, _TIMEOUT_REPLY, exchange)
                break
            messages = [{"role": "system", "content": system}, *self._past(), current, *exchange[1:]]
            check = ScreenReply(frame, text) if live_screen and task and task.mode == Mode.ACT else None
            if live_screen:
                messages[-1] = with_screen(messages[-1], frame)
                pictures += int(bool(frame and frame.jpeg))
            offered = tools
            if frame and frame.available and frame.controls_ok:
                offered = [*tools, plan_tool(points=frame.shot is not None)]
            try:
                reply = client.complete(
                    messages, offered,
                    on_text=streamer.feed,
                    cancel=cancel,
                    timeout=min(settings.request_timeout, remaining),
                )
            except LlmCancelled:
                result.status = AgentStatus.CANCELLED
                break
            except LlmError as exc:
                if not proceed():
                    result.status = AgentStatus.CANCELLED
                    break
                if result.requests == 0:
                    return self._unavailable(result, exc, started)
                result.error = str(exc)
                self._finish(result, AgentStatus.ERROR, exc.spoken, exchange)
                break
            result.requests += 1
            result.llm_ms += reply.total_ms
            if live_screen:
                log.info(
                    "Запрос Live %d, модель %.0f мс, планов %d", result.requests, reply.total_ms,
                    sum(call.name == "run_plan" for call in reply.tool_calls),
                )
            streamer.flush()
            if not proceed() or self._settings is not settings:
                result.status = AgentStatus.CANCELLED
                break
            if check and check.stale:
                # Например, приложение открылось уже во время ответа. Ввод ещё не начинался.
                continue
            if check and check.requested and not reply.tool_calls:
                # Только один повтор в рамках исходного лимита, без вымышленной реплики пользователя.
                if retried_screen:
                    result.error = "Не смог продолжить задачу по текущему окну."
                    self._finish(result, AgentStatus.ERROR, result.error, exchange)
                    break
                retried_screen = True
                next_view = Refresh(image=adaptive)
                system += "\nЭкран обновлён по твоей просьбе. Продолжай задачу, не повторяя выполненные шаги."
                continue
            exchange.append(reply.assistant_message())
            if not reply.tool_calls:
                result.status = AgentStatus.DONE
                break
            finish: tuple[AgentStatus, str] | None = None
            refresh = False
            waited_for_view = False
            sequence = (
                task is not None and task.mode == Mode.ACT and frame is not None and frame.controls_ok
                and len(reply.tool_calls) > 1 and all(c.name == "run_plan" for c in reply.tool_calls)
                and adjacent_clicks(frame, [c.arguments for c in reply.tool_calls])
            )
            for call in reply.tool_calls:
                # Один запрос на ожидание можно совместить с переходом, не делая лишний снимок.
                wait_for_view = live_screen and call.name == "refresh_screen" and not waited_for_view
                if (
                    cancel.is_set() or self._settings is not settings or finish
                    or (refresh and not wait_for_view)
                ):
                    # После смены окна остальные вызовы относятся к старому кадру.
                    # Модель должна продолжить по новому, а не считать это отказом пользователя.
                    skipped = (
                        _DEFERRED_TOOL if refresh and not finish and not cancel.is_set() else _CANCELLED_TOOL
                    )
                    exchange.append({"role": "tool", "tool_call_id": call.id, "content": skipped})
                    continue
                if wait_for_view and task:
                    step, next_view = self._refresh(
                        len(result.steps) + 1, call.arguments, task, time_left, allow_image=allow_image
                    )
                    checked = None
                    waited_for_view = True
                    refresh = True
                elif call.name == "run_plan" and frame and frame.available and frame.controls_ok and task:
                    outcome = run_plan(
                        call.arguments, frame=frame, executor=self._executor, task=task,
                        phrase=text, confirmer=confirmer, time_left=time_left,
                    )
                    step = AgentStep(len(result.steps) + 1, call.name, {}, outcome.status.value, outcome.text)
                    checked = outcome.checked
                    if outcome.finished:
                        finish = AgentStatus.DONE, outcome.text
                    else:
                        # Только разные известные цели из того же ответа. После сбоя
                        # не начинать следующий клик, даже если он сам по себе допустим.
                        continue_clicks = sequence and outcome.status == StepStatus.DONE
                        refresh = task.mode != Mode.PLAN and not continue_clicks
                elif call.name in hidden or call.name in ("run_plan", "refresh_screen"):
                    # Одного исключения из схемы мало: модель всё равно может прислать вызов.
                    step = AgentStep(
                        len(result.steps) + 1, call.name, {}, "forbidden", "Инструмент недоступен"
                    )
                else:
                    step = self._run_tool(
                        len(result.steps) + 1, call.name, call.arguments, text, confirmer,
                        cancel, request, task,
                    )
                if planning and step.status in ("cancelled", "forbidden"):
                    finish = AgentStatus.CANCELLED, "Действие отменено." if step.status == "cancelled" else (
                        "Это действие недоступно. Задача остановлена."
                    )
                elif (
                    live_screen and task and task.mode != Mode.PLAN
                    and (call.name in NAVIGATION_TOOLS or call.name == "run_shell")
                ):
                    refresh = True
                result.steps.append(step)
                if on_step is not None:
                    on_step(step)
                message = {"role": "tool", "tool_call_id": call.id, "content": step.text}
                image = None
                if call.name in ("get_active_window", "describe_screen") and call.name not in hidden:
                    message["_screen"] = True
                if call.name == "describe_screen" and call.name not in hidden:
                    if self._attachments is not None and step.status == "done":
                        image = self._attachments()
                    if image and settings.active.vision:
                        hidden = _HIDDEN_TOOLS
                    hidden = (*hidden, "describe_screen")
                    tools = self._executor.registry.tools(exclude=hidden)
                if step.status in _FAILED_STEPS:
                    message["_is_error"] = True
                elif image and settings.active.vision:
                    message["_image"] = base64.b64encode(image).decode("ascii")
                exchange.append(message)
            if not proceed():  # в том числе на последнем шаге — не озвучиваем превышение лимита
                result.status = AgentStatus.CANCELLED
                break
            if finish:
                self._finish(result, *finish, exchange)
                break
            if task is not None and task.mode != Mode.ACT and task.titles and not refresh:
                self._finish(result, AgentStatus.DONE, task.summary(), exchange)
                break
        else:
            self._finish(result, AgentStatus.STEP_LIMIT, _STEP_LIMIT_REPLY, exchange)

        if live and result.status is AgentStatus.CANCELLED and len(exchange) == 1:
            # «Нет, покороче» должно относиться к прерванному вопросу, даже если API ещё молчал.
            exchange.append({"role": "assistant", "content": f"{result.text} [Ответ прерван]".strip()})
        if self._settings is settings:
            if planning and result.steps:
                # Аргументы run_plan могут содержать имена элементов и текст с экрана.
                reply_text = result.text if result.status == AgentStatus.DONE else "[Задача прервана]"
                exchange = [user, {"role": "assistant", "content": reply_text}]
            self._remember(exchange)
        result.total_ms = (self._clock() - started) * 1000
        if live_screen:
            log.info("Экран Live: чтение %.0f мс, снимков для модели %d", screen_ms, pictures)
        log.info(
            "Агент: %s, запросов %d (нейросеть %.0f мс), инструментов %d, всего %.0f мс",
            result.status, result.requests, result.llm_ms, len(result.steps), result.total_ms,
        )  # fmt: skip
        return result

    # --- Внутреннее ------------------------------------------------------------------

    def _get_client(self) -> ChatClient:
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    @staticmethod
    def _refresh(
        number: int, raw: str, task: LiveTask, time_left: Callable[[], float], *, allow_image: bool
    ) -> tuple[AgentStep, Refresh]:
        """Просьба о новом кадре. Сам захват произойдёт при следующем обращении к модели."""
        try:
            request = Refresh.model_validate_json(raw)
        except ValidationError:
            return AgentStep(number, "refresh_screen", {}, "error", "Проверь параметры запроса"), Refresh()
        if request.image and not allow_image:
            return AgentStep(number, "refresh_screen", {}, "error", "Снимок недоступен"), Refresh()
        # Для просмотра загружающегося окна оставляем небольшую паузу. Поиск и снимок нужны сразу.
        immediate = (request.image or request.query.strip()) and "wait_ms" not in request.model_fields_set
        if not task.delay(0 if immediate else request.wait_ms / 1000, time_left=time_left):
            if task.active and time_left() <= 0:
                return AgentStep(number, "refresh_screen", {}, "error", _TIMEOUT_REPLY), Refresh()
            return AgentStep(number, "refresh_screen", {}, "cancelled", "Ожидание остановлено"), Refresh()
        return AgentStep(number, "refresh_screen", {}, "done", "Обновление экрана по запросу"), request

    def _screen_permitted(self, text: str, previous: str = "") -> bool:
        return bool(
            self._settings.enabled
            and not self._executor.dry_run
            and not screen_declined(text)
            and not screen_declined(previous)
            and (
                self._settings.auto_screen
                or screen_requested(text, self._name)
                or screen_requested(previous, self._name)
            )
        )

    def _screen_safe(self) -> bool:
        try:
            action = self._executor.registry.get("describe_screen")
        except UnknownActionError:
            return False
        return self._executor.policy.base_risk(action) is Risk.SAFE

    def can_observe(self, text: str, previous: str = "") -> bool:
        """Разрешение на экран даёт пользователь для задачи. Модель не может его расширить."""
        return self._screen is not None and self._screen_permitted(text, previous) and self._screen_safe()

    def _turn_context(
        self, text: str, user: dict[str, Any], now: datetime, live: bool, cancel: threading.Event,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Разовый запрос вне пошагового Live. Один кадр на реплику."""
        blocked = _HIDDEN_TOOLS + _SCREEN_TOOLS
        if cancel.is_set() or not self._screen_permitted(text):
            return user, blocked
        if self._snapshot is None:
            # У агента без службы снимков остаются доступные инструменты реестра.
            if live and not screen_requested(text, self._name):
                return user, blocked
            if not live and self._window_provider is not None:
                try:
                    context = build_context(now, self._window_provider())
                    user = {**user, "content": f"{context}\n{text}"}
                except Exception:
                    log.debug("Не удалось узнать активное окно для контекста")
            return user, _HIDDEN_TOOLS + ("click_screen",)
        if not self._screen_safe():
            return user, blocked
        vision = self._settings.active.vision
        try:
            description, jpeg = self._snapshot(vision)
        except Exception as exc:
            log.warning("Экран недоступен (%s)", type(exc).__name__)
            return {**user, "content": f"[Не удалось получить экран.]\n{user['content']}"}, blocked
        current = {
            "role": "user",
            "content": f"{build_context(now)}\n[Данные экрана]\n{description}\n[Конец данных экрана]\n{text}",
        }
        hidden = _HIDDEN_TOOLS + ("describe_screen",)
        if vision and jpeg:
            current["_image"] = base64.b64encode(jpeg).decode("ascii")
        else:
            hidden += ("click_screen",)
        return current, hidden

    def _past(self) -> list[dict[str, Any]]:
        return [message for exchange in self._history for message in exchange]

    def _remember(self, exchange: list[dict[str, Any]]) -> None:
        """Сохраняет обмен, если нейросеть успела ответить.

        Снимки экрана нужны только в своей задаче: в истории они не пересылаются с каждой просьбой.
        """
        if len(exchange) > 1 and self._settings.history > 0:
            history = []
            for message in exchange:
                saved = {k: v for k, v in message.items() if k not in ("_image", "_screen")}
                if message.get("_screen"):
                    saved["content"] = "Данные экрана относились к этой реплике."
                history.append(saved)
            self._history.append(history)
            del self._history[: -self._settings.history]
        self._last_activity = self._clock()

    def _say(self, result: AgentResult, sentence: str) -> None:
        result.text = f"{result.text} {sentence}".strip()
        self._speaker.say(sentence)

    def _finish(
        self, result: AgentResult, status: AgentStatus, reply: str, exchange: list[dict[str, Any]]
    ) -> None:
        """Задача не завершена моделью: говорим почему и закрываем обмен ответом ассистента."""
        result.status = status
        self._say(result, reply)
        exchange.append({"role": "assistant", "content": reply})

    def _unavailable(self, result: AgentResult, exc: LlmError, started: float) -> AgentResult:
        log.info("Нейросеть недоступна: %s", exc)
        result.status = AgentStatus.ERROR
        result.error = str(exc)
        self._say(result, exc.spoken)
        result.total_ms = (self._clock() - started) * 1000
        return result

    def _run_tool(
        self,
        number: int,
        name: str,
        raw_args: str,
        phrase: str,
        confirmer: Confirmer | None,
        cancel: threading.Event,
        request: str | None = None,
        task: LiveTask | None = None,
    ) -> AgentStep:
        """Выполняет вызов инструмента; любой исход становится текстом для модели."""
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return AgentStep(number, name, {}, "error", "Ошибка: аргументы не в формате JSON")
        if not isinstance(args, dict):
            return AgentStep(number, name, {}, "error", "Ошибка: аргументы должны быть объектом JSON")
        try:
            planned = self._executor.plan([(name, args)])
        except UnknownActionError:
            return AgentStep(number, name, args, "error", f"Ошибка: инструмента {name} нет")
        except ArgsError as exc:
            return AgentStep(number, name, args, "error", f"Ошибка в аргументах: {exc}")
        run = self._executor.run(
            planned,
            source="llm",
            phrase=phrase,
            question=confirm_question(planned[0]),
            confirmer=confirmer,
            cancel=cancel,
            request=request,
            live=task,
        )
        if run.status is StepStatus.CANCELLED:
            text = "Пользователь не подтвердил действие, оно не выполнено"
        elif run.status is StepStatus.FORBIDDEN:
            text = f"Отказано политикой безопасности. {run.last_text}"
        else:
            text = run.last_text or "Готово"
        return AgentStep(number, name, planned[0].args_dict(), run.status.value, text)
