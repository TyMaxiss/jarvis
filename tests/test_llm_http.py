"""Агент через настоящий SDK openai и HTTP: локальный сервер отвечает потоком SSE.

Проверяет то, чего не видно на подделках: что SDK отправляет extra_body в теле запроса
(так DeepSeek получает {"thinking": {"type": "disabled"}}), а ответ с вызовом
инструмента, пришедший потоком, доходит до действия и обратно к модели.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from assistant.actions.executor import ActionExecutor
from assistant.actions.registry import ActionRegistry
from assistant.config import LlmConfig
from assistant.journal import ActionJournal
from assistant.llm.agent import Agent
from assistant.logging_setup import SecretMasker
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy
from tests.conftest import RecordingSpeaker


def sse(chunks: list[dict[str, Any]]) -> bytes:
    body = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks)
    return (body + "data: [DONE]\n\n").encode("utf-8")


def delta_chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class Provider:
    """OpenAI-совместимый сервер: первый ответ — вызов инструмента, второй — текст."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.tool = "open_app"
        self.arguments = {"name": "Телеграм"}
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                provider.requests.append(json.loads(self.rfile.read(length)))
                provider.headers.append({k.lower(): v for k, v in self.headers.items()})
                if len(provider.requests) == 1:
                    args = json.dumps(provider.arguments, ensure_ascii=False)
                    body = sse(
                        [
                            delta_chunk({"role": "assistant", "content": None, "tool_calls": [
                                {"index": 0, "id": "call_1", "type": "function",
                                 "function": {"name": provider.tool, "arguments": args[:5]}}]}),
                            delta_chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[5:]}}]}),
                            delta_chunk({}, finish="tool_calls"),
                        ]
                    )  # fmt: skip
                else:
                    body = sse(
                        [
                            delta_chunk({"role": "assistant", "content": "Открыл "}),
                            delta_chunk({"content": "Телеграм."}),
                            delta_chunk({}, finish="stop"),
                        ]
                    )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def provider() -> Iterator[Provider]:
    server = Provider()
    yield server
    server.server.shutdown()


def test_terra_without_reasoning_sends_and_executes_one_live_plan(provider: Provider) -> None:
    from assistant.actions.screen import Screen
    from assistant.llm.client import LlmClient
    from tests.test_live_plan import FIRST, SECOND, TWO, World
    from tests.test_responses import chatgpt

    world = World()
    model = "gpt-6.1-terra"
    settings = chatgpt(model, base_url=provider.url, effort_by_model={model: "none"})
    provider.tool, provider.arguments = "run_plan", TWO
    world.agent = Agent(
        settings, world.executor, world.speaker, screen=Screen(world.desktop),
        client_factory=lambda: LlmClient(settings, api_key="sk-test"),
    )
    assert world.run().ok and world.desktop.pressed == [FIRST, SECOND]
    (request,) = provider.requests
    assert request["model"] == model and request["reasoning_effort"] == "none"
    assert "messages" in request and "input" not in request
    assert "run_plan" in [tool["function"]["name"] for tool in request["tools"]]
    assert world.speaker.said == [TWO["summary"]]


@pytest.mark.parametrize("live", [False, True])
def test_agent_over_http(
    provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    from assistant.actions.screen import Screen, register
    from assistant.main import make_agent
    from tests.test_screen import FakeDesktop

    monkeypatch.setenv("TEST_LLM_KEY", "test-secret-key-123")
    opened: list[str] = []
    registry = ActionRegistry()

    @registry.action("open_app", "Открыть программу")
    def open_app(name: str) -> str:
        opened.append(name)
        return f"Открываю {name}"

    executor = ActionExecutor(
        registry, SafetyPolicy(), StaticConfirmer(True), ActionJournal(tmp_path / "j.jsonl", SecretMasker())
    )
    settings = LlmConfig.model_validate(
        {
            "profile": "local",
            "profiles": {
                "local": {
                    "base_url": provider.url,
                    "model": "test-model",
                    "api_key_env": "TEST_LLM_KEY",
                    "extra_body": {"thinking": {"type": "disabled"}},
                }
            },
        }
    )
    speaker = RecordingSpeaker()
    if live:
        settings.active.vision = True
        screen = Screen(FakeDesktop())
        register(registry, screen)
        agent = make_agent(settings, executor, speaker, "джарвис", screen)
    else:
        agent = Agent(settings, executor, speaker)
    result = agent.run("запусти телегу", live=live)

    assert result.ok and opened == ["Телеграм"]
    assert speaker.said == ["Открыл Телеграм."]
    first, second = provider.requests
    assert first["model"] == "test-model" and first["stream"] is True
    assert first["thinking"] == {"type": "disabled"}  # extra_body попал в тело запроса
    names = [tool["function"]["name"] for tool in first["tools"]]
    if live:
        assert "describe_screen" not in names and "click_screen" in names
        message = first["messages"][1]
        assert message["role"] == "user" and message == second["messages"][1]
        text, image = message["content"]
        assert text["text"].endswith("запусти телегу") and "1280×720" in text["text"]
        assert image["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
        assert screen.take_image() is None
    else:
        assert names == ["open_app"]
    assert provider.headers[0]["authorization"] == "Bearer test-secret-key-123"
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Открываю Телеграм",
    }


@pytest.mark.parametrize("view", ["image", "auto", "tree"])
def test_live_plan_roundtrip_and_replan_over_http(
    provider: Provider, monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    from assistant.actions.screen import Screen
    from assistant.main import make_agent
    from tests.test_live_plan import FIRST, SECOND, TWO, World

    monkeypatch.setenv("JARVIS_LOCAL_STUB_KEY", "local-test-only")
    provider.tool = "run_plan"
    provider.arguments = {**TWO, "done": False}
    settings = LlmConfig.model_validate(
        {
            "profile": "local",
            "live_view": view,
            "profiles": {
                "local": {
                    "base_url": provider.url,
                    "model": "test-model",
                    "api_key_env": "JARVIS_LOCAL_STUB_KEY",
                    "vision": True,
                }
            },
        }
    )
    w = World()
    agent = make_agent(settings, w.executor, w.speaker, "джарвис", Screen(w.desktop))
    result = agent.run("Включи сетку", live=True, task=w.task)
    assert result.ok and w.desktop.pressed == [FIRST, SECOND]
    first, second = provider.requests
    names = {tool["function"]["name"] for tool in first["tools"]}
    assert "run_plan" in names and not names.intersection({"click_screen", "click_ui_element", "hotkey"})
    if view != "image":
        assert not w.desktop.frames and "data:image/" not in str(provider.requests)
        assert "«Сетка» выкл" in first["messages"][1]["content"]
        assert "«Сетка» выкл" not in str(second)
        assert second["messages"][-1]["role"] == "tool"
        assert "«Сетка» вкл" in second["messages"][-1]["content"]
        assert ("image" in str(first["tools"])) == (view == "auto")
        return
    assert w.desktop.frames == 2
    before, initial = first["messages"][1]["content"]
    # Chat Completions принимает картинку только от user. Она относится к результату
    # инструмента, а в исходной реплике во втором запросе остаётся только сама просьба.
    original, call, after, photo = second["messages"][1:]
    assert original["role"] == "user" and original["content"].endswith("Включи сетку")
    assert "«Сетка» выкл" in before["text"] and "«Сетка» выкл" not in str(second)
    assert call["tool_calls"][0]["function"]["name"] == "run_plan"
    assert after["role"] == "tool" and after["tool_call_id"] == "call_1"
    assert "«Сетка» вкл" in after["content"]
    assert photo["role"] == "user"
    current = photo["content"][-1]
    assert current["type"] == "image_url" and initial != current
    assert json.dumps(second).count("data:image/") == 1
