"""OpenCode Console через настоящий SDK с подменённым транспортом. Нет списаний и ключей."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import openai
import pytest

from assistant import __version__
from assistant.config import LlmConfig
from assistant.llm import opencode
from assistant.llm.client import LlmClient, LlmError
from assistant.llm.providers import PROVIDERS, build_profile, check_connection
from tests.test_llm_http import delta_chunk, sse

KEY = "oc_sk_test-secret-1234567"


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Request]:
    calls: list[httpx2.Request] = []

    def send(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        if request.method == "GET":
            rows = [
                {"id": opencode.FAST, "type": "chat", "api": {"chat-completions": {}}},
                {"id": "future-model"},
                {"id": "text-only", "capabilities": {"tools": {"supported": False}}},
                {"id": "no-tools", "capabilities": {"tools": False}},
                {"id": "chat-with-tools", "capabilities": {"tools": True}},
                {"id": "claude-sonnet-5-5", "api": {"messages": {}}},
                {"id": "embedding", "type": "embedding"},
                {"id": "deepseek-v4.1-flash-free"},
            ]
            return httpx2.Response(200, json={"object": "list", "data": rows})
        model = json.loads(request.content)["model"]
        if model == "missing":
            return httpx2.Response(400, json={"error": {"message": f"Model unavailable: {KEY}"}})
        if model == "private":
            return httpx2.Response(400, json={"name": "ModelUnavailableError", "data": {"message": "no"}})
        if model == "deepseek-v4-pro":
            return httpx2.Response(400, json={"error": {"message": "Model is unavailable"}})
        if model == "invalid":
            return httpx2.Response(400, json={"error": {"message": f"Invalid format {KEY}"}})
        if model == "denied":
            return httpx2.Response(401, json={"error": {"message": f"Bad key {KEY}"}})
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse([delta_chunk({"content": "Готово."}, finish="stop")]),
        )

    sdk = openai.OpenAI

    def factory(**kwargs: Any) -> openai.OpenAI:
        return sdk(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(send)))

    monkeypatch.setattr(openai, "OpenAI", factory)
    return calls


@pytest.mark.parametrize(
    ("name", "prefix", "model"),
    [
        ("opencode_go", "go/", "deepseek-v4.1-flash-fast"),
        ("opencode_zen", "", "deepseek-v4.1-flash-ultra-fast"),
    ],
)
def test_catalog_and_chat_have_separate_paths(
    requests: list[httpx2.Request], name: str, prefix: str, model: str
) -> None:
    settings = LlmConfig.model_validate({"profile": name, "profiles": {name: {"model": model}}})
    client = LlmClient(settings, api_key=KEY)
    assert settings.active.vision and model == PROVIDERS[name].models[0]
    assert client.list_models() == ["chat-with-tools", opencode.FAST, "future-model"]
    assert str(requests[0].url) == f"https://opencode.ai/inference/{prefix}v1/models"
    for text in ("привет", "а теперь?"):
        assert client.complete([{"role": "user", "content": text}]).text == "Готово."
    for req in requests[1:]:
        assert str(req.url) == f"https://opencode.ai/inference/{prefix}openai/v1/chat/completions"
        body = json.loads(req.content)
        assert body["model"] == model and body["stream"] is True
        assert body["thinking"] == {"type": "disabled"}
    session = requests[0].headers["x-opencode-session"]
    assert session
    for req in requests:
        assert req.headers["x-opencode-session"] == session
        assert req.headers["user-agent"] == f"Jarvis-Assistant/{__version__}"
        assert req.headers["authorization"] == "Bearer " + KEY
    assert check_connection(settings, api_key=KEY).ok
    assert json.loads(requests[-1].content)["tools"][0]["function"]["name"] == "ping"
    assert requests[-1].headers["x-opencode-session"] != session


def test_go_supports_other_models_without_deepseek_parameters(requests: list[httpx2.Request]) -> None:
    settings = LlmConfig(profile="opencode_go")
    assert settings.active.model == opencode.FAST
    assert opencode.ULTRA not in PROVIDERS["opencode_go"].models
    profile = build_profile(settings, "opencode_go", "other-model")
    assert not profile.vision
    settings.profiles["opencode_go"] = profile
    assert check_connection(settings, api_key=KEY).ok
    assert "thinking" not in json.loads(requests[0].content)


@pytest.mark.parametrize("model", ["missing", "private", "deepseek-v4-pro", "invalid", "denied"])
def test_open_code_errors_do_not_retry_on_paid_endpoint(
    requests: list[httpx2.Request], model: str, caplog: pytest.LogCaptureFixture
) -> None:
    settings = LlmConfig(profile="opencode_go")
    settings.active.model = model
    with caplog.at_level("INFO"):
        result = check_connection(settings, api_key=KEY)
    assert not result.ok and KEY not in result.error and KEY not in caplog.text
    if model in ("missing", "private", "deepseek-v4-pro"):
        assert "400 Model unavailable" in result.error and "список моделей" in result.error
        assert ("Global" in result.error) == model.startswith("deepseek-")
    elif model == "invalid":
        assert "Invalid format" in result.error
    else:
        assert "не принял ключ API" in result.error
    assert len(requests) == 1 and "/go/" in requests[0].url.path


@pytest.mark.parametrize("legacy", [{}, {"model": "deepseek-v4-flash-free"}])
def test_old_zen_never_silently_spends_money(requests: list[httpx2.Request], legacy: dict[str, str]) -> None:
    settings = LlmConfig.model_validate(
        {
            "profile": "opencode_zen",
            "profiles": {"opencode_zen": {"base_url": "https://opencode.ai/zen/v1", **legacy}},
        }
    )
    assert settings.active.base_url == opencode.MODELS
    with pytest.raises(LlmError, match="OpenCode Go"):
        LlmClient(settings, api_key=KEY).complete([])
    assert not requests


def test_custom_endpoint_does_not_send_key_to_opencode(requests: list[httpx2.Request]) -> None:
    settings = LlmConfig.model_validate(
        {
            "profile": "opencode_zen",
            "profiles": {"opencode_zen": {"base_url": "https://example.org/v1", "model": "custom"}},
        }
    )
    LlmClient(settings, api_key=KEY).list_models()
    assert str(requests[0].url) == "https://example.org/v1/models"
    assert "x-opencode-session" not in requests[0].headers
