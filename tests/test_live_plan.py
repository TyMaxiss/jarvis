"""Live — одна программа, проверки на ПК, без настоящего ввода и без ключей API."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from assistant.actions import input as keys
from assistant.actions import screen, system
from assistant.actions.executor import ActionExecutor
from assistant.actions.registry import ActionRegistry
from assistant.actions.screen import Element, Rect, Screen
from assistant.config import LlmConfig
from assistant.live import runner
from assistant.live.access import LiveAccess
from assistant.live.plan import plan_tool
from assistant.live.task import LiveSession
from assistant.llm.agent import Agent, AgentStatus
from assistant.llm.client import LlmClient
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy
from tests.conftest import RecordingSpeaker, wait_until
from tests.llm_fakes import FakeOpenAI, factory_for, text_reply, tool_reply
from tests.test_responses import Server, chatgpt, completed
from tests.test_screen import NOTEPAD, FakeDesktop, element

FIRST = element("CheckBox", "Сетка", 20, 10, state="выкл", automation_id="grid")
SECOND = element("Button", "Применить", 60, 80)
RESULT = element("Text", "Готово", 50, 200)


def step(number: int, name: str, new: str = "") -> dict[str, Any]:
    return {
        "kind": "click",
        "title": f"Нажать «{name}»",
        "element": number,
        "label": name,
        "expect": {"kind": "tree_text", "text": new} if new else {"kind": "none"},
    }


def plan(*steps: dict[str, Any], done: bool = False) -> dict[str, Any]:
    return {"app": "notepad.exe", "steps": list(steps), "done": done, "summary": "Параметры применены."}


TWO = plan(step(1, "Сетка", "Сетка вкл"), step(2, "Применить", "Готово"), done=True)


class Desktop(FakeDesktop):
    def __init__(self) -> None:
        super().__init__(elements=[FIRST, SECOND])
        self.frames = 0
        self.reads = 0
        self.after: Callable[[], None] | None = None

    def visible_elements(self, hwnd: int) -> list[Element]:
        self.reads += 1
        return super().visible_elements(hwnd)

    def screenshot(self, hwnd: int) -> tuple[Rect, Image.Image]:
        self.frames += 1
        return Rect(-600, 0, 0, 400), Image.new("RGB", (600, 400), "white" if not self.pressed else "red")

    def press(self, hwnd: int, choose: Callable[[list[Element]], Element]) -> tuple[Element, str]:
        chosen, kind = super().press(hwnd, choose)
        self.update(chosen)
        if self.after:
            self.after()
        return chosen, kind

    def update(self, chosen: Element) -> None:
        if chosen == FIRST:
            self.elements[0] = replace(FIRST, state="вкл")
        elif chosen == SECOND:
            self.elements.append(RESULT)


class Ask(StaticConfirmer):
    """Как на телефоне с отключёнными обычными вопросами."""

    def confirm_optional(self, question: str) -> bool:
        return True


class World:
    def __init__(
        self,
        *responses: list[Any],
        vision: bool = False,
        automatic: bool = True,
        mode: str = "act",
        live_view: str = "image",  # Сценарии с координатами требуют снимок при каждом запросе.
    ) -> None:
        self.desktop = Desktop()
        service = Screen(self.desktop)
        registry = ActionRegistry()
        self.speaker = RecordingSpeaker()
        keys.register(registry)
        screen.register(registry, service)
        system.register(registry, self.speaker)
        self.calls: list[str] = []

        @registry.action("open_app", "Открыть программу")
        def open_app(name: str) -> str:
            self.calls.append(name)
            return "Открыто"

        @registry.action("shutdown", "Выключить компьютер")
        def shutdown() -> str:
            self.calls.append("shutdown")
            return "Выполнено"

        self.ask = Ask(False)
        self.executor = ActionExecutor(registry, SafetyPolicy(), self.ask, Mock())
        self.fake = FakeOpenAI(list(responses))
        cfg = LlmConfig.model_validate(
            {
                "profile": "ollama",
                "auto_screen": automatic,
                "live_view": live_view,
                "profiles": {"ollama": {"vision": vision}},
            }
        )
        self.agent = Agent(
            cfg,
            self.executor,
            self.speaker,
            screen=service,
            client_factory=lambda: LlmClient(cfg, factory=factory_for(self.fake)),
        )
        self.session = LiveSession()
        assert self.session.select(mode)
        self.task = self.session.begin("task", threading.Event(), self.speaker.say)
        self.task._input = lambda: None  # Не зависит от ввода на машине, где идут тесты.

    def run(self, phrase: str = "Примени параметры") -> Any:
        return self.agent.run(phrase, task=self.task, live=True)

    def tools(self) -> set[str]:
        return {tool["function"]["name"] for tool in self.fake.requests[0]["tools"]}


@pytest.fixture(autouse=True)
def quick_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "_CHECK_SECONDS", 0.02)


def test_schema_keeps_titles_and_inlines_references() -> None:
    schema = plan_tool()["function"]["parameters"]
    row = schema["properties"]["steps"]["items"]
    assert "title" in row["properties"] and "$ref" not in str(schema) and "$defs" not in str(schema)


@pytest.mark.parametrize("vision", [False, True])
def test_steps_checked_locally_done_in_one_request(vision: bool) -> None:
    w = World(tool_reply(("run_plan", TWO)), vision=vision)
    result = w.run()
    assert result.ok and result.requests == 1 and result.text == TWO["summary"]
    assert w.desktop.pressed == [FIRST, SECOND]
    assert w.desktop.frames == int(vision) and w.desktop.reads >= 5
    assert "run_plan" in w.tools() and not (set(runner_tools()) & w.tools())
    assert "Сетка" in str(w.fake.requests[0]["messages"])
    assert w.task.index == 2 and len(w.task.titles) == 2


def runner_tools() -> tuple[str, ...]:
    return "describe_screen", "click_ui_element", "click_screen", "mouse_click", "hotkey", "type_text"


def test_replan_refreshes_once_and_hides_stale_data_from_next_turn() -> None:
    w = World(
        tool_reply(("run_plan", plan(step(1, "Сетка", "Сетка вкл"))), ("open_app", {"name": "лишнее"})),
        tool_reply(("run_plan", plan(step(2, "Применить", "Готово"), done=True))),
        text_reply("Да."),
        vision=True,
    )
    assert w.run().ok
    assert not w.calls and w.desktop.pressed == [FIRST, SECOND]
    assert w.desktop.frames == 2
    messages = [str(req["messages"]) for req in w.fake.requests]
    assert "«Сетка» выкл" in messages[0] and "«Сетка» вкл" in messages[1]
    assert messages[1].count("data:image/") == 1 and "«Сетка» выкл" not in messages[1]
    assert w.run("А теперь без экрана?").ok
    history = str(w.fake.requests[-1]["messages"][1:])
    assert "Сетка" not in history and "data:image/" not in history and "Параметры применены" in history


@pytest.mark.parametrize("level", [None, "high"])
@pytest.mark.parametrize("view", ["auto", "image"])
def test_terra_effort_applies_to_every_live_plan(level: str | None, view: str) -> None:
    def respond(number: int, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            completed(
                {
                    "type": "function_call",
                    "name": "run_plan",
                    "id": f"fc_{number}",
                    "call_id": f"call_{number}",
                    "arguments": json.dumps(task),
                    "status": "completed",
                }
            )
        ]

    w = World()
    model = "gpt-6.1-terra"
    settings = chatgpt(model, effort_by_model={model: level} if level else {}).model_copy(
        update={"live_view": view}
    )
    server = Server(
        respond(1, plan(step(1, "Сетка", "Сетка вкл"))),
        respond(2, plan(step(2, "Применить", "Готово"), done=True)),
    )
    w.agent = Agent(
        settings,
        w.executor,
        w.speaker,
        screen=Screen(w.desktop),
        client_factory=lambda: server.client(settings),
    )
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    assert len(server.requests) == 2
    for request in server.requests:
        assert request["model"] == model and request["reasoning"] == {"effort": level or "low"}
        assert str(request["input"]).count("data:image/") == int(view == "image")
    updated = server.requests[1]["input"]
    assert "«Сетка» выкл" not in str(updated)
    last = updated[-1]
    assert last["type"] == "function_call_output" and last["call_id"] == "call_1"
    if view == "image":
        assert "«Сетка» вкл" in last["output"][0]["text"]
        assert last["output"][-1]["type"] == "input_image"
    else:
        assert "«Сетка» вкл" in last["output"] and not w.desktop.frames


@pytest.mark.parametrize("phrase,automatic", [("без экрана", True), ("Привет", False)])
def test_screen_opt_out_blocks_forged_plans(phrase: str, automatic: bool) -> None:
    w = World(tool_reply(("run_plan", TWO)), automatic=automatic, vision=True)
    assert w.run(phrase).status == AgentStatus.CANCELLED
    assert "run_plan" not in w.tools() and not w.desktop.frames and not w.desktop.reads
    assert not w.desktop.pressed


@pytest.mark.parametrize(
    "name",
    [
        "Отправить",
        "Оплатить",
        "Удалить",
        "Send",
        "Checkout",
        "Delete",
        "От&править",
        "Переместить в корзину",
        "btnSendMessage",
        "Pay_Now",
        "Перевести 500 ₽",
        "Перевести на карту",
        "Do not save",
        "Отпра\u200bвить",
    ],
)
def test_real_button_label_wins_over_model_and_paired_phone_bypass(name: str) -> None:
    disguised = {**step(1, name), "title": "Далее", "risky": False}
    w = World(tool_reply(("run_plan", plan(disguised)), ("open_app", {"name": "ещё"})))
    w.desktop.elements[0] = replace(SECOND, name=name)
    result = w.run()
    assert result.status == AgentStatus.CANCELLED and len(w.ask.questions) == 1
    assert name in w.ask.questions[0] and not w.desktop.pressed and not w.calls


@pytest.mark.parametrize(
    "bad",
    [
        step(99, "Лишний"),
        step(2, "Отмена"),
        {**step(2, "Применить"), "junk": "x"},
        {"kind": "type", "text": "a\nb", "title": "Ввод", "expect": {"kind": "none"}},
        {"kind": "click", "at": [5, 5], "title": "Подмена", "expect": {"kind": "none"}},
    ],
)
def test_bad_last_step_rejects_full_plan(bad: dict[str, Any]) -> None:
    w = World(tool_reply(("run_plan", plan(step(1, "Сетка"), bad))), text_reply("Не получилось."))
    failed = w.run().steps[0]
    assert failed.status == "failed" and "Value error" not in failed.text
    assert not w.desktop.pressed


@pytest.mark.parametrize("change", ["different_window", "replaced_button", "already_there", "disabled"])
def test_first_failed_check_stops_plan_and_reads_fresh_window(change: str) -> None:
    w = World(tool_reply(("run_plan", TWO)), text_reply("Уточните."), vision=True)

    def changed() -> None:
        if change == "different_window":
            w.desktop.window = replace(NOTEPAD, pid=301, title="Появилось новое окно")
        elif change == "already_there":
            w.desktop.elements[0] = FIRST
        else:
            w.desktop.elements[1] = (
                replace(SECOND, name="Стереть")
                if change == "replaced_button"
                else (replace(SECOND, enabled=False))
            )

    if change == "already_there":
        w.desktop.elements.append(replace(RESULT, name="Сетка вкл"))
    w.desktop.after = changed
    result = w.run()
    assert result.steps[0].status == "failed" and w.desktop.pressed == [FIRST]
    assert w.desktop.frames == 2 and result.text == "Уточните."


def test_preview_shows_all_without_click_or_question() -> None:
    w = World(tool_reply(("run_plan", TWO)), mode="plan")
    w.desktop.elements[0] = replace(FIRST, automation_id="delete")
    result = w.run()
    assert result.ok and "Сетка" in result.text and "Применить" in result.text
    assert w.task.index == 2 and not w.ask.questions and not w.desktop.pressed


def test_guide_waits_for_user_changes_and_checks_them() -> None:
    w = World(tool_reply(("run_plan", TWO)), mode="guide")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            for index, target in enumerate([FIRST, SECOND], 1):
                assert wait_until(lambda n=index: w.task.snapshot()["phase"] == "guide" and w.task.index == n)
                w.desktop.update(target)
                assert w.session.control("task", "next", index=index)
            assert future.result(timeout=3).ok
            assert not w.desktop.pressed and not w.ask.questions
        finally:
            w.task.control("stop")


def test_coordinate_guard_asks_and_uses_physical_monitor_origin() -> None:
    click = {"kind": "click", "at": [20, 40], "title": "Метка", "expect": {"kind": "none"}}
    w = World(tool_reply(("run_plan", plan(click))), text_reply("Да."), vision=True)
    w.ask.answer = True
    assert w.run().ok
    assert w.ask.questions and w.desktop.clicks == [(-580, 40, "left", False)]


def test_guard_after_confirmation_rejects_new_window() -> None:
    w = World(tool_reply(("run_plan", plan({**step(1, "Сетка"), "risky": True}))), text_reply("Стоп."))

    def switch(_: str) -> bool:
        w.desktop.window = replace(NOTEPAD, pid=55)
        return True

    w.ask.confirm = switch  # type: ignore[method-assign]
    assert w.run().steps[0].status == "failed" and not w.desktop.pressed


def test_plan_schema_is_serializable() -> None:
    assert json.loads(json.dumps(plan_tool()))["function"]["name"] == "run_plan"


def test_uncertain_step_is_not_replayed_without_new_confirmation() -> None:
    press = step(2, "Применить", "Не появится")
    retry = {**press, "title": "Сделайте ещё раз"}
    w = World(
        tool_reply(("run_plan", plan(press, step(1, "Сетка")))),
        tool_reply(("run_plan", plan(retry))),
        vision=True,
    )
    views = []
    w.session.on_change = views.append
    result = w.run()
    assert result.status == AgentStatus.CANCELLED
    assert w.desktop.pressed == [SECOND] and len(w.ask.questions) == 1
    assert "Повторить" in w.ask.questions[0] and w.desktop.frames == 2
    assert any(v.get("issues") == [1] and v["steps"] == [press["title"]] for v in views)
    assert w.task.snapshot()["issues"] == [1]


@pytest.mark.parametrize("kind", ["type", "key"])
@pytest.mark.parametrize("change", ["none", "password", "other_focus"])
def test_keys_require_the_right_focused_field(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    change: str,
) -> None:
    text = "Письмо" if kind == "type" else "Ctrl+A"
    command = {**step(1, "Поиск"), "text": text, "kind": kind}
    w = World(tool_reply(("run_plan", plan(command))), text_reply("Уточните."))
    w.desktop.elements = [
        element("Edit", "Поиск", 10, 10, focused=change != "other_focus", password=change == "password"),
        element("Edit", "Другое", 50, 80, focused=change == "other_focus"),
    ]
    entered = []

    def send(value: str, *, guard: Callable[[], None]) -> None:
        guard()
        entered.append(value)

    monkeypatch.setattr(runner, "press_hotkey", send)
    monkeypatch.setattr(runner, "type_unicode", send)
    result = w.run()
    assert entered == ([text] if change == "none" else [])
    assert result.steps[0].status == ("done" if change == "none" else "failed")
    if change == "password":
        assert "«Поиск»" not in str(w.fake.requests[0]["messages"])


def test_preview_never_calls_regular_tools() -> None:
    w = World(tool_reply(("open_app", {"name": "Калькулятор"}), ("shutdown", {})), mode="plan")
    result = w.run()
    assert result.ok and all(s.status == "dry_run" for s in result.steps)
    assert len(result.steps) == 2 and not w.ask.questions and not w.calls
    assert "Калькулятор" in result.text and "Выключить" in result.text


def test_manual_input_during_wait_blocks_following_action() -> None:
    delay = {"kind": "wait", "seconds": 0.2, "title": "Подождать", "expect": {"kind": "none"}}
    w = World(tool_reply(("run_plan", plan(delay, step(1, "Сетка")))))
    tick = [1]
    w.task._input = lambda: tick[-1]
    w.task.input_finished()
    ready = threading.Event()
    w.session.on_change = lambda view: ready.set() if view["index"] == 1 else None
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert ready.wait(2)
            tick.append(2)
            assert wait_until(lambda: w.task.snapshot()["phase"] == "paused")
            assert not w.desktop.pressed and not future.done()
            w.task.control("stop")
            assert future.result(timeout=2).status == AgentStatus.CANCELLED
        finally:
            w.task.control("stop")


def test_user_intervention_while_locating_an_element_aborts_before_press() -> None:
    w = World(tool_reply(("run_plan", plan(step(1, "Сетка")))), text_reply("Проверил."))
    w.task._input = lambda: int(w.desktop.reads >= 2)
    w.task.input_finished()
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert wait_until(lambda: w.task.snapshot()["phase"] == "paused")
            assert not w.desktop.pressed
            assert w.task.control("resume")
            assert future.result(timeout=3).steps[0].status == "failed"
            assert not w.desktop.pressed
        finally:
            w.task.control("stop")


@pytest.mark.parametrize("plan_wait", [False, True])
def test_stop_interrupts_wait_without_running_next_step(plan_wait: bool) -> None:
    pause = {"kind": "wait", "title": "Подождать", "seconds": 9, "expect": {"kind": "none"}}
    reply = (
        tool_reply(("run_plan", plan(pause, step(1, "Сетка"))))
        if plan_wait
        else tool_reply(("wait", {"seconds": 9}), ("open_app", {"name": "Калькулятор"}))
    )
    w = World(reply)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert wait_until(lambda: w.task.index == 1)
            assert w.task.control("stop")
            assert future.result(timeout=2).status == AgentStatus.CANCELLED
            assert not w.calls and not w.desktop.pressed
        finally:
            w.task.control("stop")


def test_intervention_during_local_verification_prevents_fresh_upload() -> None:
    w = World(tool_reply(("run_plan", plan(step(1, "Сетка", "Сетка вкл")))), vision=True)
    # Первое чтение даёт контекст, второе проверяет цель, третье — проверка после действия.
    w.task._input = lambda: int(w.desktop.reads >= 3)
    w.task.input_finished()
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert wait_until(lambda: w.task.snapshot()["phase"] == "paused")
            assert w.desktop.pressed == [FIRST] and w.desktop.frames == 1
            assert w.task.control("stop")
            assert future.result(timeout=3).status == AgentStatus.CANCELLED
            assert len(w.fake.requests) == 1 and w.desktop.frames == 1
        finally:
            w.task.control("stop")


def test_pause_during_capture_discards_the_unsent_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(text_reply("Вижу."), vision=True)
    original = w.desktop.screenshot

    def capture(hwnd: int) -> tuple[Rect, Image.Image]:
        result = original(hwnd)
        if w.desktop.frames == 1:
            w.task.control("pause")
        return result

    monkeypatch.setattr(w.desktop, "screenshot", capture)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert wait_until(lambda: w.task.snapshot()["phase"] == "paused")
            assert not w.fake.requests
            w.desktop.elements = [RESULT]
            assert w.task.control("resume")
            assert future.result(timeout=3).ok
            assert len(w.fake.requests) == 1 and w.desktop.frames == 2
            content = str(w.fake.requests[0]["messages"])
            assert "«Готово»" in content and "«Сетка»" not in content
        finally:
            w.task.control("stop")


@pytest.mark.parametrize(
    ("kind", "value"), [("type", "D"), ("key", "D"), ("key", "Ctrl+V"), ("key", "Ctrl+Shift+X")]
)
def test_input_in_non_text_control_always_asks(
    monkeypatch: pytest.MonkeyPatch, kind: str, value: str
) -> None:
    command = {**step(1, "Команды"), "text": value, "kind": kind}
    w = World(tool_reply(("run_plan", plan(command))))
    w.desktop.elements = [element("ListItem", "Команды", 70, 50, focused=True)]
    typed = Mock()
    monkeypatch.setattr(runner, "type_unicode", typed)
    monkeypatch.setattr(runner, "press_hotkey", typed)
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.ask.questions) == 1 and not typed.called


@pytest.mark.parametrize("final", ["button", "enter"])
def test_messenger_only_asks_for_actual_send(monkeypatch: pytest.MonkeyPatch, final: str) -> None:
    chat = element("ListItem", "Мария", 20, 70)
    field = element("Edit", "Отправить сообщение", 50, 180, automation_id="sendMessageBox")
    send = element("Button", "Отправить", 250, 180)
    draft = {"kind": "type", "title": "Подготовить сообщение для отправки", "text": "Привет"}
    commit = (
        {**step(3, send.name), "title": "Готово"}
        if final == "button"
        else {"kind": "key", "text": "Enter", "title": "Продолжить", "expect": {"kind": "none"}}
    )
    actions = plan(
        {**step(1, chat.name), "title": "Выбрать чат для отправки сообщения"},
        {
            "kind": "wait",
            "title": "Подождать открытия окна отправки",
            "seconds": 0.01,
            "expect": {"kind": "none"},
        },
        {**step(2, field.name), "title": "Поставить курсор в поле сообщения"},
        {**draft, "expect": {"kind": "none"}},
        commit,
    )
    w = World(tool_reply(("run_plan", actions)))
    w.desktop.elements = [chat, field, send]

    def focus() -> None:
        if w.desktop.pressed[-1] == field:
            w.desktop.elements[1] = replace(field, focused=True)

    w.desktop.after = focus
    typed, pressed = Mock(), Mock()
    monkeypatch.setattr(runner, "type_unicode", typed)
    monkeypatch.setattr(runner, "press_hotkey", pressed)
    assert w.run().status == AgentStatus.CANCELLED
    assert w.desktop.pressed == [chat, field] and not pressed.called
    assert typed.call_count == 1 and typed.call_args.args == ("Привет",)
    assert len(w.ask.questions) == 1
    assert (send.name if final == "button" else "Enter") in w.ask.questions[0]


@pytest.mark.parametrize("kind,text", [("type", "Что купить?"), ("key", "Ctrl+A")])
def test_preparing_draft_in_editor_is_not_a_send(
    monkeypatch: pytest.MonkeyPatch, kind: str, text: str
) -> None:
    field = element("Edit", "Отправить сообщение", 5, 5, focused=True, automation_id="sendMessage")
    action = {**step(1, field.name), "kind": kind, "text": text, "title": "Подготовить текст для отправки"}
    w = World(tool_reply(("run_plan", plan(action))), text_reply("Готово."))
    w.desktop.elements = [field]
    typed = Mock()
    monkeypatch.setattr(runner, "type_unicode", typed)
    monkeypatch.setattr(runner, "press_hotkey", typed)
    assert w.run().ok and not w.ask.questions
    assert typed.call_count == 1 and typed.call_args.args == (text,)


@pytest.mark.parametrize("kind,text", [("type", "D"), ("key", "D")])
def test_implicit_focus_cannot_type_in_non_text_control(
    monkeypatch: pytest.MonkeyPatch, kind: str, text: str
) -> None:
    action = {"kind": kind, "text": text, "title": "Ввести текст", "expect": {"kind": "none"}}
    w = World(tool_reply(("run_plan", plan(action))), text_reply("Нужно поле ввода."))
    w.desktop.elements = [element("ListItem", "Команды", 70, 50, focused=True)]
    typed = Mock()
    monkeypatch.setattr(runner, "type_unicode", typed)
    monkeypatch.setattr(runner, "press_hotkey", typed)
    assert w.run().steps[0].status in ("failed", "cancelled")
    assert not typed.called


def coordinate_click(title: str = "Открыть поиск", **values: Any) -> dict[str, Any]:
    return {"kind": "click", "title": title, "at": [20, 40], "expect": {"kind": "none"}, **values}


@pytest.mark.parametrize("kind", ["click", "double_click"])
def test_checked_point_does_not_need_permission_for_navigation(kind: str) -> None:
    click = coordinate_click(kind=kind)
    w = World(tool_reply(("run_plan", plan(click))), text_reply("Да."), vision=True)
    w.desktop.elements = [
        element("Pane", "Отправить сообщение", -600, 0, 600, 400),
        element("Button", "Поиск", -590, 30),
    ]
    assert w.run().ok and not w.ask.questions
    assert w.desktop.clicks == [(-580, 40, "left", kind == "double_click")]
    # Кадр до шага и после него отправлены в модель. Проверка точки остаётся на ПК.
    assert w.desktop.frames == 3 and len(w.fake.requests) == 2
    assert all(str(req["messages"]).count("data:image/") == 1 for req in w.fake.requests)


@pytest.mark.parametrize(
    ("title", "name", "automation_id", "risky"),
    [
        ("Открыть поиск", "Отправить", "", False),
        ("Далее", "Готово", "btnSendMessage", False),
        ("Далее", "Оплатить", "", False),
        ("Далее", "Удалить", "", False),
        ("Нажать кнопку для отправки", "Готово", "", False),
        ("Далее", "Готово", "", True),
    ],
)
def test_coordinate_risk_checks_actual_control_model_flag_and_title(
    title: str,
    name: str,
    automation_id: str,
    risky: bool,
) -> None:
    w = World(tool_reply(("run_plan", plan(coordinate_click(title, risky=risky)))), vision=True)
    # Название значка и первые 150 элементов не должны скрыть действие родительской кнопки.
    w.desktop.elements = [element("Image", "Иконка", -585, 35)] + [FIRST] * 150
    w.desktop.elements.append(element("Button", name, -590, 30, automation_id=automation_id))
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.ask.questions) == 1 and not w.desktop.clicks
    if name != "Готово":
        assert name in w.ask.questions[0]


@pytest.mark.parametrize("change", ["name", "disabled", "password", "picture", "monitor"])
def test_coordinate_no_longer_valid_stops_before_click(change: str) -> None:
    w = World(tool_reply(("run_plan", plan(coordinate_click()))), text_reply("Стоп."), vision=True)
    original = element("Button", "Поиск", -590, 30)
    w.desktop.elements = [original]
    screenshot = w.desktop.screenshot

    def capture(hwnd: int) -> tuple[Rect, Image.Image]:
        area, image = screenshot(hwnd)
        if w.desktop.frames == 1:
            if change == "name":
                w.desktop.elements[0] = replace(original, name="Удалить")
            elif change == "disabled":
                w.desktop.elements[0] = replace(original, enabled=False)
            elif change == "password":
                w.desktop.elements[0] = replace(original, password=True)
        elif change == "picture":
            image.paste("black", (9, 30, 30, 50))
        elif change == "monitor":
            area = Rect(0, 0, 600, 400)
        return area, image

    w.desktop.screenshot = capture  # type: ignore[method-assign]
    assert w.run().steps[0].status == "failed"
    assert not w.desktop.clicks and not w.ask.questions


@pytest.mark.parametrize("action", ["click_screen", "mouse_click"])
def test_unbound_point_still_asks_even_for_paired_phone(action: str) -> None:
    w = World()
    planned = w.executor.plan([(action, {"x": 20, "y": 40})])
    result = w.executor.run(planned, source="llm", live=w.task, confirmer=w.ask)
    assert result.status == "cancelled" and len(w.ask.questions) == 1
    assert not w.desktop.clicks


@pytest.mark.parametrize("point_first", [False, True])
def test_unverified_click_cannot_be_repeated_by_switching_target_format(point_first: bool) -> None:
    target = element("Button", "Параметры", -590, 30, automation_id="settings")
    named = step(1, target.name)
    point = coordinate_click("Параметры")
    first, second = (point, named) if point_first else (named, point)
    first["expect"] = {"kind": "tree_text", "text": "Отсутствует"}
    w = World(tool_reply(("run_plan", plan(first))), tool_reply(("run_plan", plan(second))), vision=True)
    w.desktop.elements = [target]
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.desktop.clicks) + len(w.desktop.pressed) == 1
    assert len(w.ask.questions) == 1 and "Повторить" in w.ask.questions[0]


@pytest.mark.parametrize("role,ask", [("Edit", False), ("Button", True)])
def test_local_click_uses_role_of_actual_target(role: str, ask: bool) -> None:
    w = World()
    target = element(role, "Отправить сообщение", 50, 180)
    w.desktop.elements = [target]
    raw = w.executor.plan([("click_ui_element", {"text": "Отправить сообщение"})])[0]
    bound, mandatory, question = runner.bind_click(Screen(w.desktop), w.task, raw)
    result = w.executor.run(
        [bound], source="local", live=w.task, mandatory=mandatory, question=question, confirmer=w.ask
    )
    assert result.ok != ask and len(w.ask.questions) == int(ask)
    assert w.desktop.pressed == ([] if ask else [target])
    assert not w.desktop.frames


def test_click_preserves_policy_forbidden_even_when_label_is_safe() -> None:
    w = World(tool_reply(("run_plan", plan(coordinate_click()))), vision=True)
    w.executor.policy = SafetyPolicy(["click_screen"])
    w.desktop.elements = [element("Button", "Поиск", -590, 30)]
    assert w.run().status == AgentStatus.CANCELLED
    assert not w.desktop.clicks and not w.ask.questions


@pytest.mark.parametrize(
    "label,ask",
    [
        ("Очистить поиск", False),
        ("Очистить поле поиска", False),
        ("Очистить строку поиска", False),
        ("Очистить историю чата", True),
        ("Очистить историю поиска", True),
        ("Очистить поиск и историю", True),
    ],
)
@pytest.mark.parametrize("by_point", [False, True])
def test_clearing_search_field_is_not_erasing_history(label: str, ask: bool, by_point: bool) -> None:
    action = coordinate_click(f"Нажать «{label}»") if by_point else step(1, label)
    w = World(tool_reply(("run_plan", plan(action))), text_reply("Готово."), vision=by_point)
    w.desktop.elements = [element("Button", label, -590, 30, automation_id="clearSearch")]
    assert w.run().ok != ask
    assert len(w.ask.questions) == int(ask)
    assert bool(w.desktop.clicks or w.desktop.pressed) != ask


def test_uncertain_click_still_protects_same_point_after_button_renamed() -> None:
    first = coordinate_click("Начать", expect={"kind": "tree_text", "text": "Задача создана"})
    second = coordinate_click("Продолжить")
    w = World(tool_reply(("run_plan", plan(first))), tool_reply(("run_plan", plan(second))), vision=True)
    target = element("Button", "Начать", -590, 30)
    w.desktop.elements = [target]
    click = w.desktop.click

    def change_button(*args: Any) -> None:
        click(*args)
        w.desktop.elements[0] = replace(target, name="Продолжить")

    w.desktop.click = change_button  # type: ignore[method-assign]
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.desktop.clicks) == 1
    assert len(w.ask.questions) == 1 and "Повторить" in w.ask.questions[0]


@pytest.mark.parametrize("name", ["", "Отправить сообщение"])
def test_click_inside_editor_only_focuses_the_draft(name: str) -> None:
    click = coordinate_click("Поставить курсор в поле «Отправить сообщение»")
    w = World(tool_reply(("run_plan", plan(click))), text_reply("Готово."), vision=True)
    w.desktop.elements = [element("Edit", name, -590, 30)]
    assert w.run().ok and not w.ask.questions
    assert w.desktop.clicks == [(-580, 40, "left", False)]


@pytest.mark.parametrize(
    "title", ["Открыть чат с Анной для отправки сообщения", "Выбрать чат «Анна», чтобы отправить текст"]
)
def test_opening_chat_mentions_future_send(title: str) -> None:
    action = {**step(1, "Анна"), "title": title}
    w = World(tool_reply(("run_plan", plan(action))), text_reply("Готово."))
    w.desktop.elements = [element("ListItem", "Анна", 10, 10)]
    assert w.run().ok and not w.ask.questions
    assert w.desktop.pressed == w.desktop.elements


@pytest.mark.parametrize("access", ["month", "full"])
@pytest.mark.parametrize(
    "name", ["Отправить", "Удалить", "Оплатить", "Выключить звук", "Перезагрузить вкладку"]
)
def test_explicit_live_grant_allows_sensitive_clicks(access: str, name: str) -> None:
    click = coordinate_click("Далее", risky=True)
    w = World(tool_reply(("run_plan", plan(click))), text_reply("Готово."), vision=True)
    w.executor.policy.live_access = LiveAccess().select(access)
    w.desktop.elements = [element("Button", name, -590, 30)]
    assert w.run().ok and not w.ask.questions
    assert w.desktop.clicks == [(-580, 40, "left", False)]


@pytest.mark.parametrize("by_point", [False, True])
@pytest.mark.parametrize(
    "name,identity,prompt",
    [
        ("Перезагрузка", "", "Перезагрузить компьютер?"),
        ("Завершение работы", "", "Выключить компьютер?"),
        ("Далее", "btnRestartComputer", "Перезагрузить компьютер?"),
        ("Shut down", "", "Выключить компьютер?"),
        ("Shut down anyway", "", "Выключить компьютер?"),
        ("Перезагрузить сейчас", "", "Перезагрузить компьютер?"),
        ("Restart now", "", "Перезагрузить компьютер?"),
        ("Далее", "btnShutDown", "Выключить компьютер?"),
        ("Обновить и завершить работу", "", "Выключить компьютер?"),
    ],
)
def test_power_buttons_always_ask_in_full_live(by_point: bool, name: str, identity: str, prompt: str) -> None:
    click = coordinate_click("Далее") if by_point else {**step(1, name), "title": "Далее"}
    w = World(tool_reply(("run_plan", plan(click))), vision=by_point)
    w.executor.policy.live_access = LiveAccess(mode="full")
    w.desktop.elements = [element("Button", name, -590, 30, automation_id=identity)]
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.ask.questions) == 1 and w.ask.questions[0].startswith(prompt)
    assert name in w.ask.questions[0]
    assert not w.desktop.clicks and not w.desktop.pressed


@pytest.mark.parametrize("name,asks", [("Отправить", False), ("Перезагрузить", True)])
def test_enter_checks_focused_control_in_full_live(
    name: str, asks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = {"kind": "key", "text": "Enter", "title": "Далее", "expect": {"kind": "none"}}
    w = World(tool_reply(("run_plan", plan(key))), text_reply("Готово."))
    w.executor.policy.live_access = LiveAccess(mode="full")
    w.desktop.elements = [element("Button", name, 5, 5, focused=True)]
    pressed = Mock()
    monkeypatch.setattr(runner, "press_hotkey", pressed)
    assert w.run().ok != asks
    assert pressed.called != asks and len(w.ask.questions) == int(asks)


def test_full_live_still_stops_if_target_moves() -> None:
    press = step(1, "Отправить")
    w = World(tool_reply(("run_plan", plan(press))), text_reply("Нужен новый экран."), vision=True)
    w.executor.policy.live_access = LiveAccess(mode="full")
    w.desktop.elements = [element("Button", "Отправить", -590, 30)]
    original = w.desktop.screenshot

    def change(hwnd: int) -> tuple[Rect, Image.Image]:
        w.desktop.elements[0] = element("Button", "Удалить", -590, 30)
        return original(hwnd)

    w.desktop.screenshot = change  # type: ignore[method-assign]
    assert w.run().steps[0].status == "failed"
    assert not w.desktop.pressed and not w.ask.questions


@pytest.mark.parametrize(
    "process,command,prompt,typed",
    [
        ("WindowsTerminal.exe", "Restart-Computer", "Перезагрузить компьютер?", False),
        ("cmd.exe", "shutdown /s /t 0", "Выключить компьютер?", False),
        ("powershell.exe", "format D:", "", False),
        ("pwsh.exe", "Get-Date", "", True),
        ("notepad.exe", "Restart-Computer", "", True),
    ],
)
def test_terminal_input_obeys_power_and_forbidden_rules_in_full_live(
    monkeypatch: pytest.MonkeyPatch, process: str, command: str, prompt: str, typed: bool
) -> None:
    action = {"kind": "type", "text": command, "title": "Ввести строку", "expect": {"kind": "none"}}
    payload = {**plan(action), "app": process}
    w = World(tool_reply(("run_plan", payload)), text_reply("Готово."))
    w.desktop.window = replace(NOTEPAD, process=process)
    w.desktop.elements = [element("Document", "Текст", 20, 70, focused=True)]
    w.executor.policy.live_access = LiveAccess(mode="full")
    enter = Mock()
    monkeypatch.setattr(runner, "type_unicode", enter)
    result = w.run()
    assert result.ok == typed and enter.called == typed
    assert len(w.ask.questions) == int(bool(prompt))
    if prompt:
        assert w.ask.questions[0].startswith(prompt)
    elif not typed:
        assert result.steps[0].status == "forbidden"
