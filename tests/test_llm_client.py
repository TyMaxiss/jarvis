"""Тесты клиента нейросети на поддельном OpenAI-клиенте."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import openai
import pytest

from assistant.config import LlmConfig
from assistant.llm import client as module
from assistant.llm.client import IMAGE_NOTE, LlmCancelled, LlmClient, LlmError, public_messages
from tests.conftest import wait_until
from tests.llm_fakes import (
    FakeOpenAI,
    SilentStream,
    chunk,
    connection_error,
    factory_for,
    status_error,
    text_reply,
    tool_reply,
)


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek-key-123456")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-test-key-123456")


def make(
    responses: list[object], profile: str = "deepseek", **overrides: object
) -> tuple[LlmClient, FakeOpenAI]:
    fake = FakeOpenAI(responses)
    settings = LlmConfig.model_validate({"profile": profile, **overrides})
    return LlmClient(settings, factory=factory_for(fake)), fake


@pytest.mark.parametrize(
    ("name", "sdk"), [("openai", "openai"), ("deepseek", "openai"), ("anthropic", "anthropic")]
)
def test_prepare_live_imports_only_the_sdk_off_the_voice_thread(
    name: str, sdk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = []
    monkeypatch.setattr(module, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(
        module,
        "importlib",
        SimpleNamespace(import_module=lambda name: imported.append((name, threading.current_thread()))),
    )
    settings = LlmConfig(profile=name)
    key = settings.active.api_key_env
    monkeypatch.delenv(key, raising=False)
    module.preload_sdk(settings)
    monkeypatch.setenv(key, "test")
    module.preload_sdk(settings.model_copy(update={"enabled": False}))
    module.preload_sdk(settings)
    assert wait_until(lambda: bool(imported))
    module.sys.modules[sdk] = object()
    module.preload_sdk(settings)
    assert len(imported) == 1 and imported[0][0] == sdk
    assert imported[0][1] is not threading.current_thread()


def test_deepseek_profile_request() -> None:
    client, fake = make([text_reply("Готово.")])
    reply = client.complete([{"role": "user", "content": "привет"}], tools=[{"type": "function"}])
    assert reply.text == "Готово." and reply.tool_calls == []
    assert fake.client_kwargs["base_url"] == "https://api.deepseek.com"
    assert fake.client_kwargs["api_key"] == "sk-test-deepseek-key-123456"
    assert fake.client_kwargs["max_retries"] == 2  # ТЗ: два повтора при ошибках сети, таймаутах, 429
    request = fake.requests[0]
    assert request["model"] == "deepseek-flash" and request["stream"] is True
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}  # быстрый режим без рассуждений
    assert request["tools"] == [{"type": "function"}]
    assert fake.streams[0].closed


def test_ollama_needs_no_key_and_does_not_think() -> None:
    client, fake = make([text_reply("Да.")], profile="ollama")
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.client_kwargs["api_key"]  # SDK требует непустой ключ
    assert fake.requests[0]["extra_body"] == {"reasoning_effort": "none"}
    assert "tools" not in fake.requests[0]


def test_user_profile_settings_override_defaults() -> None:
    client, fake = make(
        [text_reply("Да.")], profile="ollama", profiles={"ollama": {"model": "llama3.1:8b", "extra_body": {}}}
    )
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.requests[0]["model"] == "llama3.1:8b" and "extra_body" not in fake.requests[0]
    assert fake.client_kwargs["base_url"] == "http://localhost:11434/v1"  # остальное — из встроенного профиля


def test_missing_key_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(LlmError, match="DEEPSEEK_API_KEY"):
        make([], profile="deepseek")


def test_text_is_streamed_in_pieces() -> None:
    client, _ = make([text_reply("Сейчас ", "двенадцать ", "часов.")])
    pieces: list[str] = []
    reply = client.complete([{"role": "user", "content": "который час"}], on_text=pieces.append)
    assert pieces == ["Сейчас ", "двенадцать ", "часов."]
    assert reply.text == "Сейчас двенадцать часов."
    assert reply.first_token_ms is not None and reply.total_ms >= reply.first_token_ms


def test_tool_calls_are_assembled_from_pieces() -> None:
    client, _ = make([tool_reply(("open_app", {"name": "Telegram"}), ("volume_set", {"percent": 30}))])
    reply = client.complete([{"role": "user", "content": "рабочий режим"}])
    assert [(c.id, c.name, json.loads(c.arguments)) for c in reply.tool_calls] == [
        ("call_0", "open_app", {"name": "Telegram"}),
        ("call_1", "volume_set", {"percent": 30}),
    ]
    message = reply.assistant_message()
    assert message["tool_calls"][1]["function"]["name"] == "volume_set"


def test_reasoning_is_kept_for_next_request() -> None:
    # DeepSeek в режиме рассуждений требует вернуть reasoning_content в следующих запросах.
    client, _ = make([[chunk(reasoning_content="Нужно узнать время."), chunk("Сейчас полдень.")]])
    reply = client.complete([{"role": "user", "content": "который час"}])
    assert reply.assistant_message()["reasoning_content"] == "Нужно узнать время."


def test_cancel_stops_reading() -> None:
    cancel = threading.Event()
    client, fake = make([text_reply("раз ", "два ", "три")])

    def on_text(piece: str) -> None:
        cancel.set()

    with pytest.raises(LlmCancelled):
        client.complete([{"role": "user", "content": "считай"}], on_text=on_text, cancel=cancel)
    assert wait_until(lambda: fake.streams[0].closed)


def test_cancel_works_while_model_is_silent() -> None:
    # Нейросеть ещё не прислала ни кусочка, а пользователь сказал «стоп»: ждать её не нужно.
    silent = SilentStream(text_reply("Не ", "успел."))
    client, _ = make([silent])
    cancel = threading.Event()
    heard: list[str] = []
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(LlmCancelled):
        client.complete([{"role": "user", "content": "думай"}], on_text=heard.append, cancel=cancel)
    assert time.monotonic() - started < 1.0
    silent.release.set()
    assert wait_until(lambda: silent.closed)  # брошенный запрос закрыт
    assert heard == []


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (status_error(openai.AuthenticationError, 401, "Invalid key"), "api.deepseek.com не принял ключ API"),
        (
            status_error(openai.PermissionDeniedError, 403, "FreeTierError: only from within OpenCode"),
            "только в приложении OpenCode",
        ),
        (status_error(openai.RateLimitError, 429, "slow down"), "лимит запросов"),
        (status_error(openai.NotFoundError, 404, "no such model"), "модель deepseek-flash не найдена"),
        (status_error(openai.APIStatusError, 402, "Insufficient Balance"), "закончились деньги"),
        (status_error(openai.InternalServerError, 503, "busy"), "временно недоступен"),
        (connection_error(), "нет связи с https://api.deepseek.com"),
    ],
)
def test_errors_are_explained(error: Exception, expected: str) -> None:
    client, _ = make([error])
    with pytest.raises(LlmError, match=expected):
        client.complete([{"role": "user", "content": "привет"}])


def test_error_text_has_no_key() -> None:
    client, _ = make([status_error(openai.AuthenticationError, 401, "bad key sk-test-deepseek-key-123456")])
    with pytest.raises(LlmError) as info:
        client.complete([{"role": "user", "content": "привет"}])
    assert "sk-test" not in str(info.value)


def test_chatgpt_profile_calls_tools_without_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-123456")
    client, fake = make([text_reply("Готово.")], profile="openai")
    client.complete([{"role": "user", "content": "привет"}], tools=[{"type": "function"}])
    assert fake.client_kwargs["base_url"] == "https://api.openai.com/v1"
    assert fake.client_kwargs["api_key"] == "sk-test-openai-key-123456"
    request = fake.requests[0]
    assert request["model"] == "gpt-6-luna"
    # С GPT-5.4 Chat Completions вызывает инструменты только с reasoning_effort "none".
    assert request["reasoning_effort"] == "none"
    # temperature не передаётся: при рассуждениях модели OpenAI её не принимают.
    assert "temperature" not in request and "extra_body" not in request


def test_token_limit_parameter_depends_on_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-123456")
    client, fake = make([text_reply("Да.")], profile="openai", profiles={"openai": {"max_tokens": 500}})
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.requests[0]["max_completion_tokens"] == 500 and "max_tokens" not in fake.requests[0]
    client, fake = make([text_reply("Да.")], profiles={"deepseek": {"max_tokens": 500}})
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.requests[0]["max_tokens"] == 500 and "max_completion_tokens" not in fake.requests[0]


def test_key_typed_in_settings_is_used_before_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    fake = FakeOpenAI([])
    LlmClient(LlmConfig(), factory=factory_for(fake), api_key="sk-new-key-1234567890")
    assert fake.client_kwargs["api_key"] == "sk-new-key-1234567890"


@pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.1-terra"])
def test_openai_compatible_service_keeps_chat_completions_for_same_model_name(model: str) -> None:
    client, fake = make([text_reply("Да.")], profile="ollama", profiles={"ollama": {"model": model}})
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.requests[0]["messages"] == [{"role": "user", "content": "привет"}]
    assert "reasoning_effort" not in fake.requests[0]
    assert fake.requests[0]["extra_body"] == {"reasoning_effort": "none"}


def test_terra_explicit_none_calls_tools_via_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant.live.plan import plan_tool

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-123456")
    model = "gpt-6.1-terra"
    profile = {"model": model, "effort_by_model": {model: "none"}}
    client, fake = make([text_reply("Да.")], profile="openai", profiles={"openai": profile})
    client.complete([{"role": "user", "content": "привет"}], tools=[plan_tool()])
    (request,) = fake.requests
    assert request["model"] == model and request["reasoning_effort"] == "none"
    assert request["tools"][0]["function"]["name"] == "run_plan"
    assert not {"reasoning", "temperature", "max_tokens", "service_tier"} & request.keys()


def test_chatgpt_can_return_to_no_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-123456")
    overrides = {"gpt-6.1-terra": "high", "gpt-6-luna": "none"}
    profile = {"effort": "high", "effort_by_model": overrides}
    client, fake = make([text_reply("Да.")], profile="openai", profiles={"openai": profile})
    client.complete([{"role": "user", "content": "привет"}])
    assert fake.requests[0]["reasoning_effort"] == "none"


def test_claude_has_no_effort_none() -> None:
    with pytest.raises(ValueError, match="у Claude нет effort none"):
        LlmConfig.model_validate({"profile": "anthropic", "profiles": {"anthropic": {"effort": "none"}}})


def test_screenshot_follows_tool_results_as_user_message() -> None:
    # В Chat Completions картинку принимает только сообщение пользователя: оно идёт сразу после
    # результатов инструментов этого хода, служебные поля провайдеру не уходят.
    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": "x", "arguments": "{}"}} for i in (1, 2)
    ]
    sent = public_messages(
        [
            {"role": "user", "content": "что на экране"},
            {"role": "assistant", "content": None, "tool_calls": calls, "_native": object()},
            {"role": "tool", "tool_call_id": "c1", "content": "Окно", "_image": "QUJD"},
            {"role": "tool", "tool_call_id": "c2", "content": "Готово", "_is_error": True},
            {"role": "assistant", "content": "Вижу Блокнот."},
        ]
    )
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user", "assistant"]
    assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": "Окно"}
    assert sent[4] == {
        "role": "user",
        "content": [
            {"type": "text", "text": IMAGE_NOTE},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
        ],
    }
    assert "_native" not in sent[1] and "_is_error" not in sent[3]
