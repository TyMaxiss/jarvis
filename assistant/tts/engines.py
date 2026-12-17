"""Выбор синтезатора по сохранённым настройкам. Здесь нет проигрывателя и вывода звука."""

from __future__ import annotations

from assistant.config import AppConfig
from assistant.tts.base import TTSEngine


def configured_engine(config: AppConfig) -> TTSEngine:
    """Создать основной движок без запасного голоса. На Android запасной голос встроен."""
    tts = config.tts
    if tts.engine == "openai":
        from assistant.tts.openai_tts import openai_engine

        return openai_engine(tts)
    if tts.engine == "yandex":
        from assistant.tts.yandex_tts import YandexTTS

        return YandexTTS(tts.yandex_voice, tts.rate)
    if tts.engine == "edge":
        from assistant.tts.edge_tts import EdgeTTS

        return EdgeTTS(tts.edge_voice, tts.rate)
    if tts.engine == "sapi":
        from assistant.tts.sapi_tts import SapiTTS

        return SapiTTS(tts.sapi_voice, tts.rate)
    if tts.engine == "silero":
        from assistant.tts.silero_tts import silero_engine

        return silero_engine(config)
    from assistant.tts.piper_tts import PiperTTS

    return PiperTTS(config.resolve(tts.piper_voice), tts.rate)
