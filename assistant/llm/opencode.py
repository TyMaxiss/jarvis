"""OpenCode Console. У чата и списка моделей разные адреса, у Go и Models — разные счета."""

from __future__ import annotations

from typing import Any

GO = "https://opencode.ai/inference/go/openai/v1"
MODELS = "https://opencode.ai/inference/openai/v1"
CATALOGS = {
    GO: "https://opencode.ai/inference/go/v1",
    MODELS: "https://opencode.ai/inference/v1",
}
FLASH = "deepseek-v4.1-flash"
FAST = "deepseek-v4.1-flash-fast"
ULTRA = "deepseek-v4.1-flash-ultra-fast"
FLASH_MODELS = (FAST, FLASH, ULTRA)
FREE_NOTICE = (
    "Бесплатные модели OpenCode доступны только в приложении OpenCode. "
    "Для подписки выберите «OpenCode Go» и DeepSeek V4.1 Flash 1214 Fast. "
    "В «OpenCode Models» запросы оплачиваются отдельно."
)


def is_flash(base_url: str, model: str) -> bool:
    return base_url.rstrip("/") in CATALOGS and model in FLASH_MODELS


def supports_chat(model: Any) -> bool:
    """Модели с инструментами Chat Completions. Иногда каталог возвращает только id."""
    data = model.model_extra or {}
    api = data.get("api") or {}
    tools = (data.get("capabilities") or {}).get("tools")
    tool_support = tools.get("supported", True) if isinstance(tools, dict) else tools is not False
    return (
        bool(model.id)
        and not model.id.endswith("-free")
        and data.get("type", "chat") == "chat"
        and (not api or "chat-completions" in api)
        and tool_support
    )


def unavailable(base_url: str, model: str) -> str:
    plan = "OpenCode Go" if base_url.rstrip("/") == GO else "OpenCode Models"
    hint = (
        "Убедитесь, что у рабочего пространства есть подписка Go. "
        if plan == "OpenCode Go"
        else "Для подписки выберите «OpenCode Go». "
    )
    region = (
        " Для DeepSeek проверьте, разрешён ли регион Global в Console → Settings → Privacy → Regions."
        if model.startswith("deepseek-")
        else ""
    )
    return (
        f"{plan} не предлагает модель {model} по этому ключу (400 Model unavailable). "
        f"{hint}Обновите список моделей кнопкой рядом с ним.{region}"
    )
