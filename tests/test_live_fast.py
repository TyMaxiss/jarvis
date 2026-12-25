"""Live получает элементы окна, планирует сразу несколько действий и проверяет их локально."""

from dataclasses import replace
from typing import Any

import pytest

from assistant.config import LlmConfig
from assistant.llm.agent import AgentStatus
from tests.llm_fakes import text_reply, tool_reply
from tests.test_live_plan import FIRST, RESULT, SECOND, TWO, World, plan, step
from tests.test_screen import NOTEPAD, element


def adaptive(*replies: list[Any], **kwargs: Any) -> World:
    return World(*replies, vision=True, live_view=LlmConfig().live_view, **kwargs)


def tools(request: dict[str, Any]) -> dict[str, Any]:
    return {t["function"]["name"]: t["function"]["parameters"] for t in request["tools"]}


def test_two_known_clicks_in_separate_calls_from_one_reply_do_not_need_another_request() -> None:
    w = adaptive(tool_reply(
        ("run_plan", plan(step(1, FIRST.name))),
        ("run_plan", plan(step(2, SECOND.name, "Готово"), done=True)),
    ))
    result = w.run()
    assert result.ok and result.requests == len(w.fake.requests) == 1
    assert [s.status for s in result.steps] == ["done", "done"]
    assert w.task.index == 2 and w.desktop.pressed == [FIRST, SECOND]
    assert not w.desktop.frames


@pytest.mark.parametrize("change", ["title", "window", "removed", "renamed"])
def test_separate_calls_recheck_each_target_and_window(change: str) -> None:
    w = adaptive(tool_reply(
        ("run_plan", plan(step(1, FIRST.name))),
        ("run_plan", plan(step(2, SECOND.name))),
    ), text_reply("Проверил."))

    def changed() -> None:
        if change == "window":
            w.desktop.window = replace(NOTEPAD, hwnd=99)
        if change == "title":
            w.desktop.window = replace(NOTEPAD, title="Другое окно")
        if change == "removed":
            w.desktop.elements.pop()
        if change == "renamed":
            w.desktop.elements[1] = replace(SECOND, name="Оплатить")

    w.desktop.after = changed
    result = w.run()
    assert result.requests == 2 and [s.status for s in result.steps] == ["done", "failed"]
    assert w.desktop.pressed == [FIRST]
    messages = w.fake.requests[1]["messages"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["call_0", "call_1"]


@pytest.mark.parametrize("reason", ["risk", "repeat", "needs_check", "duplicate", "other_app", "invalid"])
def test_separate_calls_require_simple_independent_clicks(reason: str) -> None:
    first = plan(step(1, FIRST.name, "Сетка вкл" if reason == "needs_check" else ""))
    target = replace(SECOND, name="Отправить") if reason == "risk" else SECOND
    second = plan(step(1, FIRST.name) if reason == "repeat" else step(2, target.name))
    if reason == "other_app":
        second["app"] = "other.exe"
    if reason == "invalid":
        second["steps"][0]["extra"] = True
    w = adaptive(tool_reply(("run_plan", first), ("run_plan", second)), text_reply("Проверил."))
    w.desktop.elements[1] = target
    if reason == "duplicate":
        w.desktop.elements.append(replace(target, automation_id="duplicate"))
    result = w.run()
    assert result.requests == 2 and w.desktop.pressed == [FIRST] and not w.ask.questions
    assert len(result.steps) == 1 and "Действие не начиналось" in str(w.fake.requests[1])


def test_default_prefers_window_controls_even_when_model_supports_images() -> None:
    w = adaptive(tool_reply(("run_plan", TWO)))
    result = w.run("Включи сетку и примени настройки")
    assert result.ok and w.desktop.pressed == [FIRST, SECOND] and result.requests == 1
    assert w.desktop.frames == 0
    request = w.fake.requests[0]
    assert "CheckBox «Сетка» выкл" in str(request["messages"])
    assert "data:image/" not in str(request)
    assert "image" in tools(request)["refresh_screen"]["properties"]


@pytest.mark.parametrize(
    "phrase", [
        "Что сейчас на экране?", "Нажми синюю кнопку справа", "Опиши график", "Что на картинке?",
        "Что у меня на экране?", "Оцени дизайн этой страницы", "Что изображено на фотографии?",
    ]
)
def test_appearance_requests_get_picture_first(phrase: str) -> None:
    w = adaptive(text_reply("Вижу."))
    assert w.run(phrase).ok
    assert w.desktop.frames == 1 and "data:image/" in str(w.fake.requests[0]["messages"])


@pytest.mark.parametrize("reason", ["empty", "canvas", "chrome"])
def test_graphical_app_without_useful_labels_gets_image(reason: str) -> None:
    w = adaptive(text_reply("Вижу."))
    w.desktop.elements = {
        "empty": [], "canvas": [element("Pane", "Редактор", 20, 10)],
        "chrome": [element("Button", "Закрыть", 10, 10), element("Image", "", 0, 0)],
    }[reason]
    assert w.run().ok and w.desktop.frames == 1


def test_model_can_request_one_picture_then_return_to_controls() -> None:
    w = adaptive(
        tool_reply(("refresh_screen", {"wait_ms": 0, "image": True})),
        tool_reply(("run_plan", plan(step(1, "Сетка", "Сетка вкл")))),
        tool_reply(("run_plan", plan(step(2, "Применить", "Готово"), done=True))),
    )
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND] and w.desktop.frames == 1
    assert ["data:image/" in str(req["messages"]) for req in w.fake.requests] == [False, True, False]
    assert "«Сетка» вкл" in str(w.fake.requests[-1]["messages"])


@pytest.mark.parametrize("vision,view", [(False, "auto"), (True, "tree"), (False, "image")])
def test_text_only_does_not_capture_for_visual_phrase_or_forged_picture(vision: bool, view: str) -> None:
    w = World(
        tool_reply(("refresh_screen", {"wait_ms": 0, "image": True})), text_reply("Хорошо."),
        vision=vision, live_view=view,
    )
    w.desktop.elements = []
    w.run("Покажи снимок экрана")
    assert not w.desktop.frames and "data:image/" not in str(w.fake.requests)
    assert "image" not in tools(w.fake.requests[0])["refresh_screen"]["properties"]


@pytest.mark.parametrize("phrase", ["Покажи график без экрана", "Включи сетку"])
def test_auto_does_not_grant_permission(phrase: str) -> None:
    w = adaptive(tool_reply(("refresh_screen", {"image": True})), automatic="без" in phrase)
    assert w.run(phrase).status == AgentStatus.CANCELLED
    assert "refresh_screen" not in w.tools() and not w.desktop.frames and not w.desktop.reads


def test_look_up_hidden_control_in_long_window_without_screenshot() -> None:
    w = adaptive(
        tool_reply(("refresh_screen", {"query": "применить", "wait_ms": 0})),
        tool_reply(("run_plan", plan(step(1, "Применить", "Готово"), done=True))),
    )
    w.desktop.elements = [
        *(element("ListItem", f"Строка {i}", 1, i) for i in range(250)),
        replace(FIRST, password=True, name="Применить секрет"),
        SECOND,
    ]
    assert w.run().ok and w.desktop.pressed == [SECOND] and not w.desktop.frames
    assert "секрет" not in str(w.fake.requests)
    assert "Button «Применить»" not in str(w.fake.requests[0]["messages"])
    assert "Строка 20»" not in str(w.fake.requests[1]["messages"])
    assert "1. Button «Применить»" in str(w.fake.requests[1]["messages"])


def test_unrequested_controls_never_trigger_point_click_from_old_picture() -> None:
    click = {"kind": "click", "title": "Сетка", "at": [20, 40], "expect": {"kind": "none"}}
    w = adaptive(
        tool_reply(("refresh_screen", {"image": True, "wait_ms": 0})),
        tool_reply(("refresh_screen", {"wait_ms": 0})),
        tool_reply(("run_plan", plan(click))), text_reply("Нет точки."),
    )
    result = w.run()
    assert result.steps[-1].status == "failed"
    assert w.desktop.frames == 1 and not w.desktop.clicks and not w.desktop.pressed


def follow(label: str, expected: str = "Готово") -> dict[str, Any]:
    action = step(1, label, expected)
    del action["element"]
    return action


def reveal(next_button: str = "Применить") -> dict[str, Any]:
    return plan(step(1, "Сетка", next_button), follow(next_button), done=True)


def test_one_plan_can_use_the_new_unique_result_shown_by_the_previous_step() -> None:
    w = adaptive(tool_reply(("run_plan", reveal())))
    w.desktop.elements = [FIRST]

    def show_button() -> None:
        w.desktop.elements.append(SECOND)
        w.desktop.after = None

    w.desktop.after = show_button
    result = w.run("Включи сетку и примени настройки")
    assert result.ok and w.desktop.pressed == [FIRST, SECOND] and result.requests == 1
    assert w.desktop.reads == 5 and not w.desktop.frames and not w.ask.questions


@pytest.mark.parametrize("reason", ["ambiguous", "disabled", "password", "partial", "dialog"])
def test_new_result_requires_a_single_safe_exact_control_in_same_window(reason: str) -> None:
    w = adaptive(tool_reply(("run_plan", reveal())), text_reply("Уточните."))
    w.desktop.elements = [FIRST]

    def show_button() -> None:
        if reason == "dialog":
            w.desktop.window = replace(NOTEPAD, hwnd=900, title="Диалог")
        w.desktop.elements.extend({
            "ambiguous": [SECOND, replace(SECOND, automation_id="other")],
            "disabled": [replace(SECOND, enabled=False)],
            "password": [replace(SECOND, password=True)],
            "partial": [replace(SECOND, name="Применить ко всем")],
            "dialog": [SECOND],
        }[reason])

    w.desktop.after = show_button
    result = w.run()
    assert w.desktop.pressed == [FIRST] and not w.ask.questions and result.steps[0].status == "failed"
    assert result.text == "Уточните."


@pytest.mark.parametrize("caption,access", [("Перезагрузка", "full"), ("Отправить", "ask")])
def test_actual_risk_of_new_control_decided_before_click(caption: str, access: str) -> None:
    from assistant.live.access import LiveAccess

    w = adaptive(tool_reply(("run_plan", reveal(caption))))
    w.executor.policy.live_access = LiveAccess().select(access)
    w.desktop.elements = [FIRST]
    w.desktop.after = lambda: w.desktop.elements.append(replace(SECOND, name=caption))
    assert w.run().status == AgentStatus.CANCELLED
    assert w.desktop.pressed == [FIRST] and len(w.ask.questions) == 1


@pytest.mark.parametrize(
    "steps", [[follow("Сетка")], [step(1, "Сетка"), follow("Другая")],
              [step(1, "Сетка", "А"), follow("Б")]],
)
def test_label_without_matching_previous_check_rejected_before_first_action(steps: list[Any]) -> None:
    w = adaptive(tool_reply(("run_plan", plan(*steps))), text_reply("Уточните."))
    assert w.run().steps[0].status == "failed" and not w.desktop.pressed


def test_existing_control_is_not_the_new_result_with_the_same_caption() -> None:
    w = adaptive(tool_reply(("run_plan", reveal())), text_reply("Уточните."))
    w.desktop.after = lambda: w.desktop.elements.append(replace(RESULT, name="Применить"))
    assert w.run().steps[0].status == "failed"
    assert w.desktop.pressed == [FIRST]


def test_search_waits_for_the_actual_result_instead_of_clicking_the_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from assistant.live import runner

    search = {
        "kind": "type", "title": "Найти чат", "text": "Маша", "element": 1, "label": "Поиск",
        "expect": {"kind": "tree_text", "text": "Маша"},
    }
    chat = element("ListItem", "Маша", 20, 200, automation_id="chat")
    w = adaptive(tool_reply(("run_plan", plan(search, follow("Маша", "Чат открыт"), done=True))))
    w.desktop.elements = [element("Edit", "Поиск", 10, 5, focused=True)]
    original = w.desktop.visible_elements

    def type_query(text: str, **kwargs: Any) -> None:
        kwargs["guard"]()
        w.desktop.elements.append(element("Text", text, 10, 100))

    def search_result(hwnd: int) -> Any:
        if w.desktop.reads == 3:
            w.desktop.elements.append(chat)
        return original(hwnd)

    w.desktop.after = lambda: w.desktop.elements.append(replace(RESULT, name="Чат открыт"))
    monkeypatch.setattr(runner, "type_unicode", type_query)
    monkeypatch.setattr(w.desktop, "visible_elements", search_result)
    result = w.run("Найди чат с Машей")
    assert result.ok and w.desktop.pressed == [chat] and result.requests == 1
    assert not w.desktop.frames and not w.ask.questions


def test_replan_uses_the_just_verified_tree_once_and_rereads_before_input() -> None:
    w = adaptive(
        tool_reply(("run_plan", plan(step(1, "Сетка", "Сетка вкл")))),
        tool_reply(("run_plan", plan(step(2, "Применить", "Готово"), done=True))),
    )
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    assert w.desktop.reads == 5 and not w.desktop.frames
    assert "«Сетка» вкл" in str(w.fake.requests[1]["messages"])


@pytest.mark.parametrize("reason", ["window", "title", "pause", "refresh", "none"])
def test_verified_tree_does_not_replace_a_requested_or_necessary_refresh(reason: str) -> None:
    first = step(1, "Сетка", "" if reason == "none" else "Сетка вкл")
    commands = [("run_plan", plan(first))]
    if reason == "refresh":
        commands.append(("refresh_screen", {"wait_ms": 0}))
    w = adaptive(tool_reply(*commands), text_reply("Хорошо."))

    def change_window(call: Any) -> None:
        if call.action != "run_plan":
            return
        if reason == "pause":
            assert w.task.control("pause") and w.task.control("resume")
        if reason == "window":
            w.desktop.window = replace(NOTEPAD, hwnd=900)
        if reason == "title":
            w.desktop.window = replace(NOTEPAD, title="Другое окно")
        w.desktop.elements = [RESULT]

    result = w.agent.run("Включи сетку", task=w.task, live=True, on_step=change_window)
    assert result.ok and "Text «Готово»" in str(w.fake.requests[1]["messages"])
    assert w.desktop.reads == (3 if reason == "none" else 4)


def test_an_old_tree_cannot_be_used_for_a_later_request() -> None:
    from assistant.live.desktop import CheckedTree, Tree

    tree = Tree(NOTEPAD, [FIRST])
    assert CheckedTree(tree, 4, at=0).fresh(4) is None
    assert CheckedTree(tree, 4).fresh(5) is None


@pytest.mark.parametrize(
    "args,expected", [({"image": True}, 0), ({"query": "Поле"}, 0), ({"query": "A", "wait_ms": 90}, 0.09)],
)
def test_image_or_search_does_not_wait_unless_requested(
    args: dict[str, Any], expected: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = adaptive(tool_reply(("refresh_screen", args)), text_reply("Готово."))
    delays: list[float] = []

    def delay(seconds: float, **kwargs: Any) -> bool:
        delays.append(seconds)
        return True

    monkeypatch.setattr(w.task, "delay", delay)
    assert w.run().ok and delays == [expected]


@pytest.mark.parametrize("phrase", ["Открой папку", "Что на экране?"])
def test_uia_failure_can_be_described_but_cannot_be_used_for_unverified_input(
    monkeypatch: pytest.MonkeyPatch, phrase: str,
) -> None:
    w = adaptive(tool_reply(("run_plan", TWO)))

    def fail(hwnd: int) -> Any:
        raise OSError("UI Automation offline")

    monkeypatch.setattr(w.desktop, "visible_elements", fail)
    assert w.run(phrase).status == AgentStatus.CANCELLED
    assert w.desktop.frames == 1 and not w.desktop.pressed
    assert "run_plan" not in w.tools() and "data:image/" in str(w.fake.requests[0])


@pytest.mark.parametrize("mode,images", [("auto", 1), ("tree", 0)])
def test_missing_literal_label_does_not_need_an_extra_model_request(
    mode: str, images: int, matcher: Any,
) -> None:
    from assistant.actions.screen import Screen
    from assistant.pipeline import Pipeline

    w = World(text_reply("Не вижу эту кнопку."), vision=True, live_view=mode)
    pipeline = Pipeline(matcher, w.executor, w.speaker, w.desktop.target_window, w.agent, Screen(w.desktop))
    result = pipeline.handle_text("Нажми на лупу", live=True)
    assert result.match.matched and result.route == "llm" and result.ok
    assert not w.desktop.pressed and len(w.fake.requests) == 1 and w.desktop.frames == images


@pytest.mark.parametrize(
    "phrase", ["Открой Фото", "Найди график работы", "Покажи график работы", "Открой папку с фотографиями"],
)
def test_a_file_or_app_name_does_not_make_a_visual_request(phrase: str) -> None:
    w = adaptive(text_reply("Хорошо."))
    assert w.run(phrase).ok and not w.desktop.frames


def test_model_needing_more_than_the_controls_gets_a_single_fresh_picture() -> None:
    w = adaptive(text_reply("Скажите «что сейчас на экране?»."), tool_reply(("run_plan", TWO)))
    assert w.run().ok and w.speaker.said == [TWO["summary"]]
    assert w.desktop.frames == 1 and w.desktop.pressed == [FIRST, SECOND]
    assert "data:image/" not in str(w.fake.requests[0]) and "data:image/" in str(w.fake.requests[1])


@pytest.mark.parametrize("change", ["title", "target", "duplicate"])
def test_new_control_is_rechecked_after_permission(
    change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = adaptive(tool_reply(("run_plan", reveal("Отправить"))), text_reply("Остановился."))
    send = replace(SECOND, name="Отправить", automation_id="send")
    w.desktop.elements = [FIRST]
    w.desktop.after = lambda: w.desktop.elements.append(send)

    def switch(_: str) -> bool:
        if change == "title":
            w.desktop.window = replace(w.desktop.window, title="Другой чат")
        elif change == "target":
            w.desktop.elements[-1] = replace(send, automation_id="other")
        else:
            w.desktop.elements.append(replace(send, automation_id="duplicate"))
        return True

    monkeypatch.setattr(w.ask, "confirm", switch)
    assert w.run().steps[0].status == "failed"
    assert w.desktop.pressed == [FIRST]


def test_revoking_live_access_during_the_press_lookup_stops_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant.live.access import LiveAccess

    w = adaptive(tool_reply(("run_plan", plan(step(1, "Отправить")))), text_reply("Остановился."))
    w.executor.policy.live_access = LiveAccess(mode="full")
    w.desktop.elements = [replace(SECOND, name="Отправить")]
    original = w.desktop.visible_elements

    def change(hwnd: int) -> Any:
        if w.fake.requests:
            w.executor.policy.live_access = LiveAccess()
        return original(hwnd)

    monkeypatch.setattr(w.desktop, "visible_elements", change)
    assert w.run().steps[0].status == "failed"
    assert not w.desktop.pressed


def test_delayed_control_gets_a_quick_retry_then_longer_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    w = adaptive(tool_reply(("run_plan", reveal())))
    w.desktop.elements = [FIRST]
    timings: list[float] = []

    def advance(timeout: float) -> bool:
        timings.append(timeout)
        if len(timings) == 2:
            w.desktop.elements.append(SECOND)
        return False

    monkeypatch.setattr(w.task.cancel, "wait", advance)
    assert w.run().ok and w.desktop.pressed == [FIRST, SECOND]
    assert timings == [0.025, 0.05]


def test_fast_win32_recheck_only_for_the_previously_selected_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from assistant.actions import winapi
    from assistant.actions.screen import WindowsDesktop
    from assistant.live.desktop import _recheck_window

    desktop = WindowsDesktop()
    user = Mock()
    user.GetForegroundWindow.return_value = NOTEPAD.hwnd
    changed = replace(NOTEPAD, pid=9999, title="Другой процесс с тем же HWND")
    fallback = Mock(return_value=replace(NOTEPAD, hwnd=999))
    monkeypatch.setattr(desktop, "target_window", fallback)
    monkeypatch.setattr(winapi, "api", lambda: user)
    monkeypatch.setattr(winapi, "window_info", lambda hwnd: changed)
    assert _recheck_window(desktop, NOTEPAD) == changed
    fallback.assert_not_called()
    user.GetForegroundWindow.return_value = 999
    assert _recheck_window(desktop, NOTEPAD).hwnd == 999
    fallback.assert_called_once()


def test_delay_log_separates_local_checks_from_the_model_and_omits_window_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from types import SimpleNamespace

    from assistant.live import runner

    now = [0.0]
    w = adaptive(tool_reply(("run_plan", TWO)))
    original = w.desktop.visible_elements

    def slow_check(hwnd: int) -> Any:
        if w.desktop.reads == 2:
            now[0] += 0.5
        return original(hwnd)

    w.desktop.elements.append(replace(RESULT, name="Личный текст"))
    monkeypatch.setattr(w.desktop, "visible_elements", slow_check)
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with caplog.at_level(logging.INFO):
        assert w.run().ok
    assert "Проверка Live: шаг 1, ожидание результата 500 мс" in caplog.text
    assert "Проверка Live: шаг 2" not in caplog.text
    assert "Запрос Live 1, модель" in caplog.text and "планов 1" in caplog.text
    assert "План Live, шагов 2, первый шаг 1" in caplog.text
    assert "снимков для модели 0" in caplog.text
    assert "Личный текст" not in caplog.text


@pytest.mark.parametrize("why", ["next", "stale", "confirmed", "paused", "risk", "unknown", "result"])
def test_immediate_recheck_of_new_button_requires_stable_id_and_no_pause(why: str) -> None:
    from assistant.actions.screen import Screen
    from assistant.live.desktop import CheckedTree, Frame, Tree
    from assistant.live.plan import Step
    from assistant.live.runner import _Bound

    w = adaptive()
    frame = Frame.read(Screen(w.desktop), vision=False)
    control = replace(SECOND, automation_id="" if why == "unknown" else "apply")
    goal = follow(control.name)
    goal["expect"] = {"kind": "tree_text", "text": "готово"} if why == "result" else {"kind": "none"}
    goal["risky"] = why == "risk"
    bound = _Bound(frame, Step.model_validate(goal), control, w.task, lambda: 1.0, False)
    tree = Tree(frame.window, [control])
    check = CheckedTree(tree, w.task.revision)
    bound.revealed = replace(check, at=check.at - 2) if why == "stale" else check
    if why == "confirmed":
        w.task.input_finished(confirmed=True)
    if why == "paused":
        assert w.task.control("pause") and w.task.control("resume")
    bound.revision = w.task.revision
    assert bound._probe_target(control) == (control if why == "next" else None)


def test_wpf_caption_has_one_button_number_but_window_checks_keep_the_full_tree() -> None:
    from assistant.actions.screen import Screen
    from assistant.live.desktop import Frame

    w = adaptive()
    button = element("Button", "Вперёд", 50, 60, width=120, height=50)
    child = element("Text", button.name, 60, 70)
    unrelated = element("Text", button.name, 60, 200)
    neighbour = element("Button", button.name, 200, 60)
    extra = replace(child, name="Дальше")
    w.desktop.elements = [button, child, unrelated, neighbour, extra]
    frame = Frame.read(Screen(w.desktop), vision=False)
    assert frame.visible == [button, unrelated, neighbour, extra]
    assert frame.seen.elements == w.desktop.elements


@pytest.mark.parametrize("switch", [False, True])
def test_region_polling_rechecks_the_window_but_not_the_tree(
    switch: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    from tests.test_live_plan import coordinate_click

    action = coordinate_click(expect={"kind": "region_change"})
    w = World(tool_reply(("run_plan", plan(action))), text_reply("Дальше."), vision=True)
    w.desktop.elements = [element("Button", "Поиск", -590, 30)]
    screenshot = w.desktop.screenshot
    last_reads = []

    def capture(hwnd: int) -> Any:
        box, image = screenshot(hwnd)
        if w.desktop.clicks and len(w.fake.requests) == 1:
            last_reads.append(w.desktop.reads)
            if len(last_reads) == 2:
                if switch:
                    w.desktop.window = replace(NOTEPAD, hwnd=72)
                return box, Image.new("RGB", image.size, "black")
        return box, image

    monkeypatch.setattr(w.desktop, "screenshot", capture)
    result = w.run()
    assert result.steps[0].status == ("failed" if switch else "done")
    assert len(w.desktop.clicks) == 1 and last_reads[:2] == [2, 2]
    assert w.desktop.reads == 3
    assert all(str(req["messages"]).count("data:image/") == 1 for req in w.fake.requests)


def test_replaced_native_control_cannot_be_used_by_old_number() -> None:
    from assistant.actions.registry import ActionError
    from assistant.live.desktop import locate

    before = replace(FIRST, native_hwnd=100)
    with pytest.raises(ActionError):
        locate([replace(before, native_hwnd=200)], before)


@pytest.mark.parametrize("case", ["state", "focus", "unknown", "moved", "same", "last"])
def test_local_change_proof_or_complete_fallback(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from assistant.actions.screen import WindowsDesktop
    from assistant.live.desktop import Frame, Tree
    from assistant.live.plan import Step
    from assistant.live.runner import _Bound

    w = adaptive()
    desktop = WindowsDesktop()
    before, after = Tree(NOTEPAD, [FIRST]), Tree(NOTEPAD, [FIRST, RESULT])
    frame = Frame(desktop, before, before.elements, None, None, None)
    control = {
        "state": replace(FIRST, state="вкл"),
        "focus": replace(FIRST, focused=True),
        "unknown": replace(FIRST, state=""),
        "moved": None,
    }.get(case, FIRST)
    read, probe = Mock(return_value=after), Mock(return_value=control)
    monkeypatch.setattr(Frame, "current", read)
    monkeypatch.setattr(Frame, "current_window", Mock(return_value=NOTEPAD))
    monkeypatch.setattr(desktop, "live_state", probe)
    action = Step.model_validate({**step(1, FIRST.name), "expect": {"kind": "screen_change"}})
    bound = _Bound(frame, action, FIRST, w.task, lambda: 1.0, True, before=before)
    assert bound.verify(last=case == "last")
    assert probe.call_count == int(case != "last")
    if case in ("state", "focus"):
        assert not read.called and bound.after is None
    else:
        assert read.call_count == 1 and bound.after and bound.after.tree is after
