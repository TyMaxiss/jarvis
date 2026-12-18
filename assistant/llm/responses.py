"""OpenAI Responses API для моделей, которым он нужен для вызова инструментов.

Разговор хранится у агента. Передаём полные элементы ответа в следующем запросе,
в том числе зашифрованные рассуждения, без сохранения ответа на сервере.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from typing import Any

from assistant.config import LlmProfile
from assistant.llm.client import LlmError, LlmRefused, LlmReply, ToolCall


def response_input(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Сообщения агента → input. Снимок может быть у реплики или результата инструмента."""
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "assistant" and "_native" in message:
            # Сохраняем порядок, phase сообщений и связь вызовов с рассуждениями.
            items.extend(message["_native"])
        elif role in ("user", "tool"):
            output = message["content"]
            if image := message.get("_image"):
                output = [
                    {"type": "input_text", "text": output},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"},
                ]
            if role == "user":
                items.append({"role": role, "content": output})
                continue
            items.append(
                {"type": "function_call_output", "call_id": message["tool_call_id"], "output": output}
            )
        else:
            if message.get("content"):
                items.append({"role": role, "content": message["content"]})
            for call in message.get("tool_calls", ()):
                function = call["function"]
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": function["name"],
                        "arguments": function["arguments"],
                    }
                )
    return items


def response_params(
    profile: LlmProfile, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Параметры, отличающиеся от Chat Completions."""
    params: dict[str, Any] = {
        "input": response_input(messages),
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if tools:
        # В реестре есть необязательные аргументы, а Responses по умолчанию требует их все.
        params["tools"] = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
    if profile.max_tokens is not None:
        params["max_output_tokens"] = profile.max_tokens
    # В прежних config.yaml у ChatGPT стоит none. Не все новые модели умеют отключать
    # рассуждения, поэтому в этом случае оставляем выбор уровня самой модели.
    if profile.effort not in (None, "none"):
        params["reasoning"] = {"effort": profile.effort}
    return params


def read_response(
    events: Generator[Any, None, None], on_text: Callable[[str], None] | None, started: float
) -> LlmReply:
    """Текст озвучиваем по мере поступления, действия отдаём только после response.completed."""
    reply = LlmReply()
    with closing(events):
        for event in events:
            if event.type == "response.output_text.delta":
                if reply.first_token_ms is None:
                    reply.first_token_ms = (time.perf_counter() - started) * 1000
                if on_text is not None:
                    on_text(event.delta)
            elif event.type == "response.refusal.done":
                raise LlmRefused("модель OpenAI отказалась отвечать на запрос")
            elif event.type == "response.incomplete":
                details = event.response.incomplete_details
                if details and details.reason == "max_output_tokens":
                    raise LlmError("ответ OpenAI превысил лимит токенов")
                raise LlmError("OpenAI не завершил ответ")
            elif event.type in ("error", "response.failed"):
                error = event if event.type == "error" else event.response.error
                raise LlmError(f"ошибка OpenAI: {error.message}" if error else "ошибка OpenAI")
            elif event.type == "response.completed":
                response = event.response
                reply.text = response.output_text
                reply.native = []
                for item in response.output:
                    if item.type == "function_call":
                        reply.tool_calls.append(ToolCall(item.call_id, item.name, item.arguments))
                    elif item.type == "message" and any(part.type == "refusal" for part in item.content):
                        raise LlmRefused("модель OpenAI отказалась отвечать на запрос")
                    reply.native.append(item.to_dict(exclude_none=True))
                if not reply.text and not reply.tool_calls:
                    raise LlmError("OpenAI вернул пустой ответ")
                if reply.first_token_ms is None:
                    if reply.text and on_text is not None:
                        on_text(reply.text)
                    reply.first_token_ms = (time.perf_counter() - started) * 1000
                reply.total_ms = (time.perf_counter() - started) * 1000
                return reply
    raise LlmError("соединение с OpenAI прервалось до конца ответа")
