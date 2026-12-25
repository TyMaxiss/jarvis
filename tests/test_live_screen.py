"""Одна просьба в Live. Промежуточные кадры нужны только до ответа модели."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest

from assistant.actions.registry import ActionError
from assistant.llm.agent import AgentStatus
from assistant.safety.policy import SafetyPolicy
from tests.conftest import wait_until
from tests.llm_fakes import text_reply, tool_reply
from tests.test_live_plan import FIRST, RESULT, SECOND, TWO, World, plan, step
from tests.test_screen import NOTEPAD

REFRESH = ("refresh_screen", {"wait_ms": 0})


def names(request: dict[str, Any]) -> set[str]:
    return {item["function"]["name"] for item in request["tools"]}


@pytest.mark.parametrize("vision", [True, False])
def test_one_live_phrase_can_wait_for_app_then_act_and_forget_screen(vision: bool) -> None:
    w = World(
        tool_reply(("open_app", {"name": "Блокнот"}), ("run_plan", TWO)),
        tool_reply(REFRESH),
        tool_reply(("run_plan", TWO)),
        text_reply("Хорошо."),
        vision=vision,
    )
    w.desktop.elements = [RESULT]
    w.desktop.window = replace(NOTEPAD, hwnd=11, title="До запуска", process="explorer.exe")

    def change_after_tool(call: Any) -> None:
        if call.action == "open_app":
            w.desktop.window = replace(NOTEPAD, title="Загрузка")
            w.desktop.elements = []
        if call.action == "refresh_screen":
            w.desktop.window = NOTEPAD
            w.desktop.elements = [FIRST, SECOND]

    phrase = "Открой Блокнот и включи сетку"
    result = w.agent.run(phrase, task=w.task, live=True, on_step=change_after_tool)
    assert result.ok and result.text == TWO["summary"]
    assert [s.action for s in result.steps] == ["open_app", "refresh_screen", "run_plan"]
    assert w.calls == ["Блокнот"] and w.desktop.pressed == [FIRST, SECOND]
    assert w.desktop.frames == (3 if vision else 0)
    for i, request in enumerate(w.fake.requests):
        assert "refresh_screen" in names(request)
        messages = request["messages"]
        assert "предложи сказать" not in messages[0]["content"]
        assert str(messages).count("data:image/") == int(vision)
        assert str(messages).count(phrase) == 1
        assert "Отменено пользователем" not in str(messages)
        if i:
            assert "До запуска" not in str(messages)
            assert "Загрузка" in str(messages) if i == 1 else "«Сетка» выкл" in str(messages)
    assert w.run("Дальше без экрана").ok
    last = w.fake.requests[-1]
    assert "refresh_screen" not in names(last)
    for private in ("data:image/", "«Сетка» выкл", "До запуска", "Загрузка"):
        assert private not in str(last["messages"])
        assert private not in str(result.steps)


def test_latest_view_is_after_tool_output_and_replaces_first_even_for_other_tools() -> None:
    w = World(tool_reply(("switch_view", {})), text_reply("Вижу."), vision=True)
    w.desktop.window = replace(NOTEPAD, title="Старая вкладка")

    @w.executor.registry.action("switch_view", "Другое окно")
    def switch_view() -> str:
        w.desktop.window = replace(NOTEPAD, title="Новая вкладка", hwnd=523)
        return "Переключено"

    assert w.run().ok
    second = w.fake.requests[1]["messages"]
    assert "Старая вкладка" not in str(second)
    body = str(second)
    assert body.index("Переключено") < body.index("Новая вкладка") < body.index("data:image/")
    assert str(second).count("data:image/") == 1 and w.desktop.frames == 2


def test_window_changes_during_capture_retry_locally_before_call(monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tool_reply(("run_plan", TWO)), vision=True)
    capture = w.desktop.screenshot

    def moving(hwnd: int) -> Any:
        data = capture(hwnd)
        if w.desktop.frames == 1:
            w.desktop.window = replace(NOTEPAD, hwnd=92, title="Загрузилось")
        return data

    monkeypatch.setattr(w.desktop, "screenshot", moving)
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    assert len(w.fake.requests) == 1 and w.desktop.frames == 2
    assert "Загрузилось" in str(w.fake.requests) and NOTEPAD.title not in str(w.fake.requests)


def test_model_can_request_fresh_view_after_capture_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    w = World(tool_reply(REFRESH), tool_reply(("run_plan", TWO)), vision=True)
    read = w.desktop.visible_elements

    def unavailable(hwnd: int) -> Any:
        if not w.fake.requests:
            raise ActionError("Секретное имя окна")
        return read(hwnd)

    monkeypatch.setattr(w.desktop, "visible_elements", unavailable)
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    assert "refresh_screen" in w.tools() and "run_plan" not in w.tools()
    assert "run_plan" in names(w.fake.requests[1]) and w.desktop.frames == 1
    assert "Секретное имя окна" not in str(w.fake.requests) + caplog.text


@pytest.mark.parametrize("cause", ["decline", "manual", "forbidden", "dry", "previous"])
def test_forged_refresh_cannot_grant_screen(cause: str) -> None:
    w = World(tool_reply(REFRESH), vision=True, automatic=cause != "manual")
    if cause == "forbidden":
        w.executor.policy = SafetyPolicy(["describe_screen"])
    if cause == "previous":
        w.task.previous = "Дальше без экрана."
    w.executor.dry_run = cause == "dry"
    result = w.run("Без экрана" if cause == "decline" else "Продолжай")
    assert result.status == AgentStatus.CANCELLED
    assert not ({"run_plan", "refresh_screen", "describe_screen"} & w.tools())
    assert not w.desktop.frames and not w.desktop.reads and not w.desktop.pressed


def test_confirmation_for_one_manual_request_does_not_extend_to_next_turn() -> None:
    w = World(
        tool_reply(REFRESH), tool_reply(("run_plan", TWO)), text_reply("Да."), vision=True, automatic=False
    )
    assert w.run("Посмотри на экран и включи сетку").ok
    assert w.desktop.frames == 2 and w.desktop.pressed == [FIRST, SECOND]
    assert w.run("А теперь?").ok
    last = w.fake.requests[-1]
    assert not ({"run_plan", "refresh_screen"} & names(last))
    assert "data:image/" not in str(last) and w.desktop.frames == 2


def test_stop_during_requested_refresh_avoids_next_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tool_reply(("refresh_screen", {"wait_ms": 2000})), vision=True)
    waiting = threading.Event()
    delay = w.task.delay

    def signal(seconds: float, **kwargs: Any) -> bool:
        waiting.set()
        return delay(seconds, **kwargs)

    monkeypatch.setattr(w.task, "delay", signal)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(w.run)
        try:
            assert wait_until(waiting.is_set)
            w.task.control("stop")
            assert future.result(timeout=1).status == AgentStatus.CANCELLED
            assert len(w.fake.requests) == 1 and w.desktop.frames == 1
        finally:
            w.task.control("stop")


@pytest.mark.parametrize(
    "phrase",
    [
        "Нажми на синюю кнопку справа",
        "Открой третий результат",
        "Открой Telegram и найди чат с Машей",
        "Нажми на лупу и найди Мишу",
        "Найди здесь диалог с Анной",
        "Открой Telegram и перейди в чат с Машей",
        "Нажми на поиск и напечатай Маша",
    ],
)
def test_live_uses_whole_visual_intent_instead_of_guessing_an_app_or_web_search(
    matcher: Any, phrase: str
) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(tool_reply(("run_plan", plan(step(2, "Применить", "Готово"), done=True))), vision=True)

    @w.executor.registry.action("web_search", "Поиск")
    def search(query: str) -> str:
        w.calls.append(query)
        return "Запущен поиск"

    @w.executor.registry.action("focus_window", "Переключить окно")
    def focus(title: str) -> str:
        w.calls.append(title)
        return "Выбрано окно"

    pipeline = Pipeline(
        matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop),
        is_app=lambda name: name.lower() == "telegram",
    )
    result = pipeline.handle_text(phrase, live=True)
    assert result.route == "llm" and result.ok and result.match.matched
    assert phrase in str(w.fake.requests[0]["messages"])
    assert w.desktop.pressed == [SECOND] and not w.calls and w.desktop.frames == 1


def test_known_app_exact_click_and_explicit_browser_search_stay_local(matcher: Any) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(vision=True)

    @w.executor.registry.action("web_search", "Поиск")
    def search(query: str) -> str:
        w.calls.append(query)
        return "Запущен поиск"

    pipe = Pipeline(
        matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop),
        is_app=lambda name: name.lower() == "visual studio",
    )
    for phrase in ("Открой Visual Studio", "Нажми на Применить", "Найди в интернете клавиатуру"):
        result = pipe.handle_text(phrase, live=True)
        assert result.route == "local" and result.ok
    assert w.desktop.pressed == [SECOND] and w.calls == ["Visual Studio", "клавиатуру"]
    assert not w.fake.requests and not w.desktop.frames


@pytest.mark.parametrize("change", ["none", "window", "label"])
def test_exact_spoken_click_sequence_is_bound_to_one_window(matcher: Any, change: str) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(vision=True)
    pipe = Pipeline(matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop))

    def intervene() -> None:
        if change == "window":
            w.desktop.window = replace(NOTEPAD, hwnd=1001)
        elif change == "label":
            w.desktop.elements[1] = replace(SECOND, name="Отправить")

    w.desktop.after = intervene
    result = pipe.handle_text("Нажми на Сетка, затем нажми на Применить", live=True)
    assert result.route == "local" and result.ok == (change == "none")
    assert w.desktop.pressed == ([FIRST, SECOND] if change == "none" else [FIRST])
    assert not w.fake.requests and not w.desktop.frames


@pytest.mark.parametrize("why", ["missing", "ambiguous", "unsafe", "duplicate", "partial", "disabled"])
def test_no_partial_local_series_before_planning(matcher: Any, why: str) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(text_reply("Уточните кнопку."))
    pipe = Pipeline(matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop))
    label = SECOND.name
    if why == "missing":
        w.desktop.elements.pop()
    elif why == "ambiguous":
        w.desktop.elements.append(replace(SECOND, name="ПРИМЕНИТЬ", automation_id="other"))
    elif why == "unsafe":
        label = "Удалить"
        w.desktop.elements[1] = replace(SECOND, name=label)
    elif why == "duplicate":
        label = FIRST.name
    elif why == "partial":
        w.desktop.elements[1] = replace(SECOND, name="Применить изменения")
    else:
        w.desktop.elements[1] = replace(SECOND, enabled=False)
    result = pipe.handle_text(f"Нажми на Сетка и нажми на {label}", live=True)
    assert result.route == "llm" and len(w.fake.requests) == 1
    assert not w.desktop.pressed


def test_new_window_replaces_old_plan_without_user_prompt() -> None:
    w = World(
        tool_reply(("run_plan", TWO)),
        tool_reply(("run_plan", plan(step(1, "Применить", "Готово"), done=True))),
        vision=True,
    )

    def changed_window() -> None:
        w.desktop.window = replace(NOTEPAD, hwnd=33, title="Другое окно")
        w.desktop.elements = [SECOND]
        w.desktop.after = None

    w.desktop.after = changed_window
    result = w.run()
    assert result.ok and w.speaker.said == [TWO["summary"]]
    assert len(w.fake.requests) == 2 and w.desktop.pressed == [FIRST, SECOND]
    second = str(w.fake.requests[1]["messages"])
    assert "Другое окно" in second and "«Сетка» выкл" not in second and second.count("data:image/") == 1


def test_screenshot_failure_can_still_use_current_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tool_reply(REFRESH), tool_reply(("run_plan", TWO)), vision=True)
    capture = w.desktop.screenshot

    def missing_image(hwnd: int) -> Any:
        if w.fake.requests:
            raise OSError("Монитор недоступен")
        return capture(hwnd)

    monkeypatch.setattr(w.desktop, "screenshot", missing_image)
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    second = str(w.fake.requests[1]["messages"])
    assert "data:image/" not in second and "«Сетка» выкл" in second


@pytest.mark.parametrize("event", ["stop", "disable"])
def test_no_second_request_if_access_changes_during_capture(
    event: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = World(tool_reply(REFRESH), vision=True)
    capture = w.desktop.screenshot

    def stop_or_disable(hwnd: int) -> Any:
        data = capture(hwnd)
        if w.fake.requests:
            if event == "stop":
                w.task.control("stop")
            else:
                w.agent.reconfigure(w.agent.settings.model_copy(update={"auto_screen": False}))
        return data

    monkeypatch.setattr(w.desktop, "screenshot", stop_or_disable)
    assert w.run().status == AgentStatus.CANCELLED
    assert len(w.fake.requests) == 1 and not w.desktop.pressed and not w.speaker.said


def test_model_asking_for_another_screen_is_handled_without_speaking_or_repeating_user() -> None:
    w = World(
        tool_reply(("open_app", {"name": "Блокнот"})),
        text_reply("Скажите «что ", "сейчас на экране?»."),
        tool_reply(("run_plan", TWO)),
        vision=True,
    )
    phrase = "Открой Блокнот и включи сетку"
    result = w.run(phrase)
    assert result.ok and w.calls == ["Блокнот"] and w.desktop.pressed == [FIRST, SECOND]
    assert w.speaker.said == [TWO["summary"]] and w.desktop.frames == 3
    last = str(w.fake.requests[-1]["messages"])
    assert last.count(phrase) == 1 and "Скажите «что" not in last and last.count("data:image/") == 1


def test_screen_prompt_recovery_is_bounded() -> None:
    w = World(text_reply("Скажи «посмотри на экран»."), text_reply("Скажите «что на экране»."), vision=True)
    result = w.run()
    assert not result.ok and result.requests == w.desktop.frames == 2
    assert "Скажи" not in result.text and len(w.speaker.said) == 1


@pytest.mark.parametrize(
    "phrase,answer,automatic",
    [
        ("Открой чат с Машей", "Какой из двух чатов выбрать?", True),
        ("Как показать экран?", "Скажите «что на экране».", True),
        ("Найди чат без экрана", "Скажите «что на экране».", True),
        ("Открой чат", "Скажите «что на экране».", False),
    ],
)
def test_real_clarification_help_and_opt_out_never_trigger_recovery(
    phrase: str, answer: str, automatic: bool
) -> None:
    w = World(text_reply(answer), vision=True, automatic=automatic)
    assert w.run(phrase).ok and w.speaker.said == [answer]
    assert len(w.fake.requests) == 1 and w.desktop.frames == int(automatic and "без экрана" not in phrase)


@pytest.mark.parametrize("old_reply", ["answer", "tool"])
def test_window_opening_while_model_thinks_discards_its_old_reply(
    old_reply: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = (
        text_reply("Окно ещё не открылось. ", "Попробуйте позже.")
        if old_reply == "answer" else tool_reply(("open_app", {"name": "Устаревший вызов"}))
    )
    w = World(stale, tool_reply(("run_plan", TWO)), vision=True)
    w.desktop.window = replace(NOTEPAD, hwnd=45, title="Загрузка")
    create = w.fake.chat.completions.create

    def transition(**request: Any) -> Any:
        w.desktop.window = NOTEPAD
        return create(**request)

    monkeypatch.setattr(w.fake.chat.completions, "create", transition)
    assert w.run().ok and w.speaker.said == [TWO["summary"]]
    assert not w.calls and w.desktop.pressed == [FIRST, SECOND] and w.desktop.frames == 2
    latest = str(w.fake.requests[1]["messages"])
    assert "Загрузка" not in latest and "Устаревший" not in latest and NOTEPAD.title in latest


def test_navigation_and_refresh_together_use_one_new_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(
        tool_reply(("open_app", {"name": "Блокнот"}), ("refresh_screen", {"wait_ms": 300}), REFRESH),
        tool_reply(("run_plan", TWO)), vision=True,
    )
    delays: list[float] = []

    def delay(seconds: float, **kwargs: Any) -> bool:
        delays.append(seconds)
        return True

    monkeypatch.setattr(w.task, "delay", delay)
    result = w.run()
    assert result.ok and delays == [0.3] and w.desktop.frames == 2
    assert [s.action for s in result.steps] == ["open_app", "refresh_screen", "run_plan"]


@pytest.mark.parametrize("reason", ["manual", "once", "refused", "forbidden", "disabled_button"])
def test_failed_local_click_cannot_retry_through_model(matcher: Any, reason: str) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(vision=True, automatic=reason != "manual")
    phrase = "Нажми на синюю кнопку справа"
    if reason in ("refused", "disabled_button"):
        w.desktop.elements = [replace(SECOND, name="Отправить", enabled=reason == "refused")]
        phrase = "Нажми на Отправить"
    if reason == "forbidden":
        w.executor.policy = SafetyPolicy(["click_ui_element"])
    pipe = Pipeline(matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop))
    result = pipe.handle_text(phrase, live=True, interactive=reason != "once")
    assert result.route == "local" and not result.ok
    assert len(w.ask.questions) == int(reason == "refused")
    assert not w.fake.requests and not w.desktop.frames and not w.desktop.pressed
