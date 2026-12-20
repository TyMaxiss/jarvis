"""Панель Live и режимы не зависят от того, кто выбрал действие — матчер или модель."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from assistant.live.task import LiveTask, Mode
from tests.conftest import wait_until
from tests.test_pipeline import build


def test_preview_never_calls_local_actions_or_confirms_them(tmp_path: Path) -> None:
    pipeline, speaker, actions = build(tmp_path, confirm_answer=False)
    assert pipeline.live.select("plan")
    result = pipeline.handle_text("выключи компьютер", live=True)
    assert result.ok and not actions
    assert "План без выполнения" in result.reply and "Выключить компьютер" in result.reply
    assert pipeline.live.snapshot()["phase"] == "done"
    assert speaker.said == [result.reply]
    assert pipeline.handle_text("громкость на сорок").ok
    assert actions == ["volume:40"]


def test_guide_waits_for_each_mark_without_acting(tmp_path: Path) -> None:
    pipeline, speaker, actions = build(tmp_path)
    assert pipeline.live.select("guide")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(pipeline.handle_text, "громкость на сорок", live=True)
        try:
            assert wait_until(lambda: pipeline.live.snapshot()["phase"] == "guide")
            view = pipeline.live.snapshot()
            assert view["index"] == 1 and "40" in view["steps"][0] and not actions
            assert not pipeline.live.select("act")
            assert not pipeline.live.control("other", "next", index=1)
            assert not pipeline.live.control(view["id"], "next", index=2)
            assert pipeline.live.control(view["id"], "pause")
            assert not pipeline.live.control(view["id"], "next", index=1)
            assert pipeline.live.control(view["id"], "resume")
            assert pipeline.live.control(view["id"], "next", index=1)
            assert not pipeline.live.control(view["id"], "next", index=1)
            assert future.result(timeout=2).ok
            assert speaker.said[0].startswith("Шаг 1")
            assert not actions
        finally:
            pipeline.stop()


@pytest.mark.parametrize("event", ["stop", "steer", "disconnect"])
def test_held_guide_can_be_interrupted(tmp_path: Path, event: str) -> None:
    pipeline, _, actions = build(tmp_path)
    views = []
    pipeline.live.on_change = views.append
    pipeline.live.select("guide")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(pipeline.handle_text, "выключи компьютер", live=True)
        try:
            assert wait_until(lambda: views[-1]["phase"] == "guide")
            request = views[-1]["id"]
            if event == "disconnect":
                pipeline.stop()
            else:
                assert pipeline.live.control(request, event, text="который час")
            if event == "steer":
                assert wait_until(lambda: views[-1]["id"] != request and views[-1]["phase"] == "guide")
                assert not pipeline.live.control(request, "next", index=1)
                assert pipeline.live.control(views[-1]["id"], "next", index=1)
                assert future.result(timeout=2).text == "который час"
            else:
                assert not future.result(timeout=2).ok
            assert not actions
        finally:
            pipeline.stop()


def test_manual_input_pauses_before_the_next_action_but_own_input_does_not() -> None:
    ticks = [1]
    task = LiveTask(Mode.ACT, "a", threading.Event(), print, lambda: None, input_tick=lambda: ticks[-1])
    ticks.append(2)
    task.input_finished()
    assert task.checkpoint(hands_off=True)
    ticks.append(3)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(task.checkpoint, hands_off=True)
        try:
            assert wait_until(lambda: task.snapshot()["phase"] == "paused")
            assert not future.done()
            assert task.control("resume")
            assert future.result(timeout=2)
            assert task.checkpoint(hands_off=True) and task.revision == 1
        finally:
            task.control("stop")


def test_steering_cannot_drop_earlier_screen_opt_out(tmp_path: Path) -> None:
    from tests.llm_fakes import text_reply, tool_reply
    from tests.test_live_plan import World

    w = World(
        *(tool_reply(("open_app", {"name": "Папка"})) for _ in range(3)), text_reply("Ответ."), vision=True
    )
    pipeline, _, actions = build(tmp_path)
    pipeline.set_agent(w.agent)
    assert pipeline.live.select("guide")
    controls = iter(["Без экрана", "Уточни название", "Ещё одно уточнение"])

    def steer(view: dict) -> None:
        if view["phase"] == "guide":
            assert pipeline.live.control(view["id"], "steer", text=next(controls))

    pipeline.live.on_change = steer
    result = pipeline.handle_text("Помоги выбрать программу", live=True)
    assert result.ok and result.reply == "Ответ." and len(w.fake.requests) == 4
    assert w.desktop.frames == 1 and not w.calls and not actions
    for request in w.fake.requests[1:]:
        assert "data:image/" not in str(request["messages"])
        assert "run_plan" not in [tool["function"]["name"] for tool in request["tools"]]


def test_pause_by_voice_while_planning_withdraws_prompt_and_resumes() -> None:
    from assistant.live.task import LiveSession

    callbacks = []
    session = LiveSession()
    session.on_interrupt = callbacks.append
    task = session.begin("voice", threading.Event(), print)
    assert task.begin_speech()
    assert not task.end_speech("Пауза.")
    assert task.snapshot()["phase"] == "paused" and callbacks == ["pause"]
    assert task.begin_speech()
    assert not task.end_speech("Продолжай.")
    assert task.snapshot()["phase"] == "running"
    assert task.begin_speech() and task.end_speech("Продолжи в другой папке")
    assert callbacks == ["pause", "steer"]
    assert task.finish(False) == "Продолжи в другой папке"


def test_double_escape_requires_two_releases_on_same_task(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from assistant import hotkeys

    manager = hotkeys.HotkeyManager()
    keyboard = Mock(KEY_UP="up")
    keyboard.parse_hotkey.return_value = (((1,),),)
    manager._keyboard = keyboard
    task = [""]
    stopped = []
    clock = [0.0]
    monkeypatch.setattr(hotkeys, "time", SimpleNamespace(monotonic=lambda: clock[-1]))
    manager.add_double_escape(lambda: task[-1], lambda: stopped.append(task[-1]))
    emit = keyboard.hook.call_args.args[0]
    esc = SimpleNamespace(scan_code=1, event_type="up")
    emit(esc)
    emit(esc)
    task.append("first")
    emit(esc)
    task.append("second")
    emit(esc)
    emit(SimpleNamespace(scan_code=1, event_type="down"))
    clock.append(1.0)
    emit(esc)
    assert not stopped
    clock.append(1.25)
    emit(esc)
    assert stopped == ["second"]
    manager.close()
