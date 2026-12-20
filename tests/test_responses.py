"""ChatGPT через Responses API. Настоящий SDK OpenAI, поток событий без выхода в сеть."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest

from assistant.actions.executor import ActionExecutor
from assistant.actions.registry import ActionRegistry
from assistant.config import LlmConfig
from assistant.journal import ActionJournal
from assistant.llm.agent import Agent
from assistant.llm.client import LlmCancelled, LlmClient, LlmError, LlmRefused
from assistant.llm.providers import PROVIDERS
from assistant.logging_setup import SecretMasker
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy
from tests.conftest import RecordingSpeaker
from tests.test_llm_http import sse


def completed(*output: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {"id": "resp_1", "status": "completed", "output": output},
    }


def text_events(*pieces: str) -> list[dict[str, Any]]:
    message = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "".join(pieces), "annotations": []}],
    }
    return [{"type": "response.output_text.delta", "delta": piece} for piece in pieces] + [completed(message)]


class Server:
    def __init__(self, *answers: list[dict[str, Any]]) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    def send(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/responses"
        self.requests.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(self.answers.pop(0))
        )

    def client(self, settings: LlmConfig) -> LlmClient:
        def factory(**kwargs: Any) -> openai.OpenAI:
            return openai.OpenAI(
                **kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(self.send))
            )

        return LlmClient(settings, factory=factory, api_key="sk-test")


def chatgpt(model: str = "gpt-6.3-astra", **options: Any) -> LlmConfig:
    return LlmConfig.model_validate(
        {
            "profile": "openai",
            "profiles": {"openai": {"model": model, **options}},
        }
    )


@pytest.mark.parametrize(
    "model",
    [
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.3-astra",
    ],
)
def test_new_models_stream_via_responses(model: str) -> None:
    assert model in PROVIDERS["openai"].models
    server = Server(text_events("Первое. ", "Второе."))
    pieces: list[str] = []
    reply = server.client(chatgpt(model)).complete(
        [{"role": "user", "content": "расскажи"}], on_text=pieces.append
    )
    assert pieces == ["Первое. ", "Второе."] and reply.text == "".join(pieces)
    assert reply.first_token_ms is not None and reply.total_ms >= reply.first_token_ms
    (request,) = server.requests
    assert request["model"] == model and request["stream"] is True and request["store"] is False
    assert request["input"] == [{"role": "user", "content": "расскажи"}]
    assert not {"messages", "reasoning_effort", "temperature", "service_tier"} & request.keys()
    if model == "gpt-6.1-terra":
        assert request["reasoning"] == {"effort": "low"}
    else:
        assert "reasoning" not in request


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"effort": None}, "low"),
        ({"effort": "none"}, "low"),
        ({"effort": "high"}, "high"),
        ({"effort": "high", "effort_by_model": {"gpt-6.1-terra": "medium"}}, "medium"),
        ({"effort_by_model": {"gpt-6.1-terra": "auto"}}, None),
        ({"effort_by_model": {"gpt-6.3-astra": "max"}}, "low"),
    ],
)
def test_terra_effort_respects_manual_config_and_model_override(
    options: dict[str, Any], expected: str | None
) -> None:
    server = Server(text_events("Да."))
    server.client(chatgpt("gpt-6.1-terra", **options)).complete([{"role": "user", "content": "Привет"}])
    (request,) = server.requests
    if expected is None:
        assert "reasoning" not in request
    else:
        assert request["reasoning"] == {"effort": expected}


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-sol", "gpt-5.5", "gpt-5.4-mini"])
def test_opt_in_reasoning_uses_responses_with_tools(model: str) -> None:
    server = Server(text_events("Да."))
    tool = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}
    settings = chatgpt(model, effort_by_model={model: "xhigh"})
    server.client(settings).complete([{"role": "user", "content": "Привет"}], tools=[tool])
    (request,) = server.requests
    assert request["reasoning"] == {"effort": "xhigh"}
    assert request["tools"][0]["name"] == "ping"
    assert request["store"] is False
    assert "reasoning_effort" not in request and "service_tier" not in request


def test_live_image_is_in_first_user_message_of_responses() -> None:
    server = Server(text_events("Здесь."))
    server.client(chatgpt()).complete([{"role": "user", "content": "Куда нажать?", "_image": "aW1n"}])
    assert server.requests[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Куда нажать?"},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,aW1n"},
            ],
        }
    ]


def test_responses_round_trip_with_tools_image_and_history(tmp_path: Path) -> None:
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"}
    call = {
        "type": "function_call",
        "name": "describe_screen",
        "call_id": "call_1",
        "id": "fc_1",
        "arguments": '{"title":"Окно"}',
        "status": "completed",
    }
    server = Server(
        [
            {"type": "response.function_call_arguments.delta", "delta": '{"title":'},
            {"type": "response.output_item.done", "item": call, "output_index": 1},
            completed(reasoning, call),
        ],
        text_events("Красный ", "квадрат."),
        text_events("Да."),
    )
    settings = chatgpt(effort="low", max_tokens=1024)
    speaker = RecordingSpeaker()
    registry = ActionRegistry()
    calls = []

    @registry.action("describe_screen", "Посмотреть на экран")
    def describe_screen(title: str = "") -> str:
        calls.append(title)
        return "Снимок"

    executor = ActionExecutor(
        registry, SafetyPolicy(), StaticConfirmer(False), ActionJournal(tmp_path / "j.jsonl", SecretMasker())
    )
    agent = Agent(
        settings,
        executor,
        speaker,
        client_factory=lambda: server.client(settings),
        attachments=lambda: b"img",
    )
    result = agent.run("что на экране")
    assert result.ok and calls == ["Окно"] and speaker.said == ["Красный квадрат."]
    assert agent.run("он красный?").ok
    first, second, third = server.requests
    assert first["reasoning"] == {"effort": "low"} and first["max_output_tokens"] == 1024
    assert first["include"] == ["reasoning.encrypted_content"]
    assert first["input"][0]["role"] == "system" and first["input"][1]["content"].endswith("что на экране")
    (tool,) = first["tools"]
    assert tool["type"] == "function" and tool["name"] == "describe_screen" and tool["strict"] is False
    assert "title" in tool["parameters"]["properties"]
    assert second["input"][-3:] == [
        reasoning,
        call,
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "Снимок"},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,aW1n"},
            ],
        },
    ]
    assert third["input"][-3]["output"] == "Данные экрана относились к этой реплике."
    assert third["input"][-2]["phase"] == "final_answer"
    assert third["input"][-1]["content"].endswith("он красный?")


@pytest.mark.parametrize(
    ("events", "error", "match"),
    [
        (
            [{"type": "response.failed", "response": {"error": {"message": "Сбой", "code": "server_error"}}}],
            LlmError,
            "Сбой",
        ),
        (
            [
                {
                    "type": "response.incomplete",
                    "response": {"incomplete_details": {"reason": "max_output_tokens"}},
                }
            ],
            LlmError,
            "лимит токенов",
        ),
        ([{"type": "response.refusal.done", "refusal": "Нет"}], LlmRefused, "отказалась"),
        ([{"type": "response.function_call_arguments.delta", "delta": "{}"}], LlmError, "прервалось"),
        ([completed()], LlmError, "пустой ответ"),
    ],
)
def test_no_tool_execution_on_failed_or_partial_response(
    events: list[dict[str, Any]], error: type[LlmError], match: str
) -> None:
    with pytest.raises(error, match=match):
        Server(events).client(chatgpt()).complete([{"role": "user", "content": "проверка"}])


def test_stop_interrupts_responses_stream() -> None:
    cancel = threading.Event()
    pieces = []

    def receive(text: str) -> None:
        pieces.append(text)
        cancel.set()

    with pytest.raises(LlmCancelled):
        Server(text_events("Первое.", "Второе.")).client(chatgpt()).complete(
            [{"role": "user", "content": "расскажи"}], on_text=receive, cancel=cancel
        )
    assert pieces == ["Первое."]
