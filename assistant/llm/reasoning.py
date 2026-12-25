"""Поддерживаемые уровни рассуждений для моделей из настроек Джарвиса."""

from typing import Literal

Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
Choice = Effort | Literal["auto"]

_LEVELS = ("low", "medium", "high", "xhigh", "max")
# auto — не указывать уровень в Responses. none — Chat Completions без рассуждений.
_RESPONSES = ("auto", *_LEVELS)
_CHAT = ("none", *_LEVELS)
OPENAI = {
    "gpt-6-luna": _CHAT,
    "gpt-6.3-astra": _RESPONSES,
    "gpt-6.2-astra": _RESPONSES,
    "gpt-6.2-sol": _RESPONSES,
    "gpt-6.1-terra": ("auto", *_CHAT),
    "gpt-6.1-sol": _RESPONSES,
    "gpt-6-astra": _RESPONSES,
    "gpt-6-sol": _CHAT,
    "gpt-5.5": _CHAT[:-1],
    "gpt-5.4-mini": _CHAT[:-1],
}
ANTHROPIC = dict.fromkeys(("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"), _LEVELS)
OPTIONS = {"openai": OPENAI, "anthropic": ANTHROPIC}


def requires_responses(model: str, effort: Effort | None = None) -> bool:
    """Terra допускает Chat Completions при явном выборе none в настройках модели."""
    if model == "gpt-6.1-terra" and effort == "none":
        return False
    return model.startswith(("gpt-6-astra", "gpt-6."))
