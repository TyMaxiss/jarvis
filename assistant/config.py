"""Загрузка и валидация конфигурации (config.yaml) и секретов (.env)."""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from assistant.live.access import LiveAccess
from assistant.llm import opencode, reasoning

log = logging.getLogger(__name__)

CONFIG_FILE = "config.yaml"
EXAMPLE_FILE = "config.example.yaml"
ENV_FILE = ".env"
TIMERS_FILE = "timers.json"  # таймеры и напоминания (рядом с config.yaml)
UPDATE_FILE = "update.json"  # когда последний раз проверялись обновления (рядом с config.yaml)

# Строки из примеров прежних версий, которые config.yaml получил при создании, → их замена.
# 0.8.0: итог голосовой команды держался до следующей фразы, и оверлей «висел» — теперь выключено.
OLD_EXAMPLE_LINES = {
    "  overlay_keep: true             # итог голосовой команды виден до следующей фразы (клик — спрятать)": (
        "  overlay_keep: false            # true — итог голосовой команды"
        " виден до следующей фразы (клик — спрятать)"
    ),
}


class ConfigError(Exception):
    """Конфиг не найден, не читается или содержит ошибки."""


class _Section(BaseModel):
    """База для разделов конфига: неизвестные ключи считаются ошибкой (опечатки)."""

    model_config = ConfigDict(extra="forbid")


class GeneralConfig(_Section):
    """Общие настройки ассистента."""

    name: str = Field("джарвис", description="Имя ассистента, оно же wake word")
    name_variants: list[str] = Field(
        default_factory=lambda: ["джарвиз", "жарвис", "jarvis"],
        description="Как ещё распознаватель может записать имя; удаляется из фразы",
    )
    dry_run: bool = Field(False, description="Только логировать действия, не выполняя их")
    debug: bool = Field(False, description="Подробный лог, в том числе топ-3 кандидата матчера")
    check_updates: bool = Field(True, description="Раз в сутки проверять, не вышла ли новая версия")
    confirm_powershell: bool = Field(False, description="Подтверждать команды PowerShell на ПК")
    live_access: LiveAccess = Field(default_factory=LiveAccess, description="Доступ к ПК только в Live")
    phone_address: str = Field("", description="Локальный IPv4 для доступа с телефона. Пусто — выключен")
    confirm_phone_actions: bool = Field(
        False, description="Подтверждать рискованные действия на телефоне. Выключение подтверждается всегда"
    )


class MatcherConfig(_Section):
    """Настройки локального поиска команд."""

    threshold: float = Field(85, ge=0, le=100, description="Минимальная оценка совпадения")
    ambiguity_gap: float = Field(
        5, ge=0, le=100, description="Если два лучших кандидата ближе — фраза уходит в LLM"
    )
    filler_words: list[str] = Field(
        default_factory=lambda: [
            "пожалуйста",
            "слушай",
            "ну",
            "давай",
            "ка",
            "мне",
            "будь добр",
            "будь добра",
            "эй",
            "окей",
        ]  # fmt: skip
    )
    split_words: list[str] = Field(
        default_factory=lambda: ["а затем", "а потом", "и затем", "и потом", "затем", "потом", "и"],
        description="Союзы, по которым делятся составные фразы",
    )


class CommandsConfig(_Section):
    """Где лежат YAML-паки команд."""

    dir: Path = Path("commands")
    user_file: str = Field("my.yaml", description="Пользовательский пак: грузится последним")


class AppsConfig(_Section):
    """Поиск и запуск приложений."""

    aliases: dict[str, str] = Field(
        default_factory=dict,
        description="Разговорное название → название приложения, путь или URI",
    )
    match_threshold: float = Field(80, ge=0, le=100)
    launch_wait: float = Field(
        3.0, ge=0, le=15, description="Сколько секунд ждать появления окна после запуска"
    )
    exclude: list[str] = Field(
        default_factory=lambda: [
            "uninstall",
            "удалить",
            "удаление",
            "деинсталл",
            "readme",
            "help",
            "справка",
            "website",
            "веб-сайт",
            "documentation",
            "документация",
            "license",
            "лицензия",
            "release notes",
        ]  # fmt: skip
    )


class BrowserConfig(_Section):
    """Адреса для поиска в интернете и на YouTube."""

    search_url: str = "https://www.google.com/search?q={query}"
    youtube_search_url: str = "https://www.youtube.com/results?search_query={query}"


class VoiceConfig(_Section):
    """Голосовой ввод: микрофон, активация, определение конца фразы."""

    enabled: bool = Field(True, description="false — только ввод текстом в консоли")
    wake_word: bool = Field(True, description="Активация по имени ассистента (Vosk)")
    push_to_talk: bool = Field(True, description="Активация горячей клавишей")
    push_to_talk_key: str = "ctrl+alt+space"
    push_to_talk_mode: Literal["press", "hold"] = Field(
        "press", description="press — нажать и говорить (конец по паузе), hold — говорить, удерживая"
    )
    stop_key: str = Field("ctrl+alt+q", description="Прервать речь ассистента и задачу нейросети")
    followup_seconds: float = Field(5, ge=0, le=60, description="Сколько слушать продолжение без имени")
    live_mode: Literal["act", "plan", "guide"] = Field("act", description="Режим задач Live на ПК")
    live_timeout: int = Field(
        60, ge=10, le=600, description="Через сколько секунд тишины выключить Live режим"
    )
    listen_timeout: float = Field(6, ge=1, le=60, description="Сколько ждать начала речи после активации")
    min_silence_ms: int = Field(700, ge=200, le=3000, description="Пауза, после которой фраза закончена")
    max_phrase_seconds: float = Field(15, ge=2, le=60)
    vad_threshold: float = Field(0.5, gt=0, lt=1)
    input_device: int | str | None = Field(None, description="Номер или часть названия микрофона")
    sounds: bool = Field(True, description="Короткий сигнал «слушаю»")
    wake_confidence: float = Field(0.8, ge=0, le=1, description="Уверенность Vosk в имени ассистента")
    verify_wake_word: bool = Field(True, description="Имя должно быть и в тексте от Whisper")
    confirm_timeout: float = Field(5, ge=1, le=30, description="Сколько ждать «да» или «нет»")
    confirm_confidence: float = Field(0.7, ge=0, le=1, description="Уверенность Vosk в «да/нет»")
    stop_confidence: float = Field(
        0.8, ge=0, le=1, description="Уверенность Vosk в «стоп» / «отмена» во время задачи и речи"
    )
    vosk_model: Path = Path("models/vosk-model-small-ru-0.22")


class SttConfig(_Section):
    """Распознавание речи (faster-whisper)."""

    model: str = Field("auto", description="auto: large-v3-turbo на видеокарте, small на процессоре")
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = Field("auto", description="auto: float16 на видеокарте, int8 на процессоре")
    beam_size: int = Field(5, ge=1, le=10, description="5 — точнее, 1 — на несколько процентов быстрее")
    live_beam_size: int = Field(1, ge=1, le=10, description="Ширина поиска Whisper в режиме Live")
    cpu_threads: int = Field(
        0, ge=0, le=64, description="Потоков на процессоре; 0 — по числу ядер, но не меньше 4"
    )
    download_dir: Path = Path("models/whisper")
    prompt_app_names: int = Field(30, ge=0, le=200, description="Сколько названий программ подсказывать")


# Манера речи голосов OpenAI по умолчанию — в духе Джарвиса: вежливый ИИ-дворецкий. Голос не
# копирует ни актёра фильма, ни кого-то ещё: характер задаёт только это описание.
JARVIS_STYLE = (
    "Голос: собранный, интеллигентный ИИ-дворецкий; тёплый бархатный баритон. "
    "Произношение: чистый литературный русский, правильные ударения, без акцента. "
    "Тон: безупречно вежливый, спокойный и уверенный; лёгкая сухая ирония, когда фраза к этому "
    "располагает, — без сарказма и театральности. "
    "Темп: размеренный, без спешки; короткие паузы перед важным; чёткая дикция. "
    "Эмоции: сдержанная теплота."
)


class TtsConfig(_Section):
    """Озвучка ответов."""

    engine: Literal["piper", "silero", "edge", "sapi", "openai", "yandex"] = Field(
        "piper",
        description=(
            "piper, silero (офлайн, нейросеть), edge (онлайн, Microsoft), sapi (Windows), "
            "openai (онлайн, по ключу) или yandex (онлайн, Yandex SpeechKit по ключу)"
        ),
    )
    piper_voice: Path = Path("models/piper/ru_RU-dmitri-medium.onnx")
    silero_model: Path = Path("models/silero/v5_6_ru.pt")
    silero_speaker: Literal["aidar", "eugene", "baya", "kseniya", "xenia"] = "aidar"
    edge_voice: str = Field(
        "ru-RU-DmitryNeural", pattern=r"^[a-z]{2}-[A-Z]{2}-\w+Neural$", description="Голос Microsoft"
    )
    sapi_voice: str = Field("", description="Часть названия голоса SAPI; пусто — первый русский")
    openai_voice: str = Field("cedar", pattern=r"^[a-z]+$", description="Голос OpenAI")
    openai_model: str = Field("gpt-4o-mini-tts", min_length=1, description="Модель озвучки OpenAI")
    openai_base_url: str = Field(
        "https://api.openai.com/v1", pattern=r"^https?://", description="Адрес OpenAI-совместимого API"
    )
    openai_style: str = Field(
        JARVIS_STYLE, max_length=4000, description="Как говорить (instructions): манера, темп, характер"
    )
    yandex_voice: str = Field(
        "kirill:strict", pattern=r"^[a-z_]+(:[a-z_]+)?$", description="Голос Yandex SpeechKit[:амплуа]"
    )
    rate: float = Field(1.0, ge=0.5, le=2.0, description="Скорость речи")
    volume: float = Field(1.0, ge=0.1, le=2.0)


class LlmProfile(_Section):
    """Провайдер нейросети: OpenAI-совместимый API (DeepSeek, ChatGPT, Ollama…) или Claude."""

    title: str = Field("", description="Название в интерфейсе; пусто — имя профиля")
    provider: Literal["openai", "anthropic"] = Field(
        "openai", description="openai — любой OpenAI-совместимый API; anthropic — Claude через SDK anthropic"
    )
    base_url: str = Field("", description="Адрес API; для anthropic можно не указывать")
    model: str
    api_key_env: str = Field("", description="Переменная в .env с ключом API; пусто — ключ не нужен")
    vision: bool = Field(
        default_factory=lambda data: opencode.is_flash(data["base_url"], data["model"]),
        description="Модель принимает картинки (снимок экрана)",
    )
    temperature: float | None = Field(
        None, ge=0, le=2, description="Не задана — не передаётся: часть моделей её не принимает"
    )
    max_tokens: int | None = Field(None, ge=1, description="Предел длины ответа; для Claude — 16000")
    effort: reasoning.Effort | None = Field(
        None,
        description=(
            "Сколько модели думать перед ответом. В Chat Completions none отключает рассуждения, "
            "в Responses API оставляет уровень по умолчанию (для Terra — low)."
        ),
    )
    effort_by_model: dict[str, reasoning.Choice] = Field(
        default_factory=dict, description="Выбор для конкретных моделей имеет приоритет над effort профиля"
    )
    fallbacks: bool = Field(
        True, description="Claude: если модель откажется отвечать, повторить на рекомендованной запасной"
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict, description="Дополнительные поля запроса, например отключение рассуждений"
    )

    def effort_for(self, model: str) -> reasoning.Effort | None:
        """Уровень для запроса и интерфейса, в том числе для старых config.yaml."""
        if model in self.effort_by_model:
            choice = self.effort_by_model[model]
            return None if choice == "auto" else choice
        # Прежнее none в профиле ChatGPT означало пропуск параметра в Responses.
        if self.effort in (None, "none") and reasoning.requires_responses(model):
            return "low" if model == "gpt-6.1-terra" else None
        return self.effort

    @model_validator(mode="after")
    def _validate_profile(self) -> LlmProfile:
        if self.provider == "openai" and not self.base_url:
            raise ValueError("для провайдера openai нужен base_url — адрес OpenAI-совместимого API")
        if self.provider == "anthropic" and self.effort in ("none", "minimal"):
            raise ValueError(f"у Claude нет effort {self.effort}: используйте значения от low до max")
        for model, choice in self.effort_by_model.items():
            if choice not in reasoning.OPTIONS[self.provider].get(model, ()):
                raise ValueError(f"модель {model} не поддерживает уровень рассуждений {choice}")
        return self


# Профили из ТЗ. Пользовательские настройки профиля дополняют эти, а не заменяют целиком.
DEFAULT_LLM_PROFILES: dict[str, dict[str, Any]] = {
    "deepseek": {
        "title": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
        "vision": True,
        "temperature": 0.3,
        # Для команд нужен быстрый режим без рассуждений (api-docs.deepseek.com, Thinking Mode).
        "extra_body": {"thinking": {"type": "disabled"}},
    },
    "openai": {
        "title": "ChatGPT",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-6-luna",
        "api_key_env": "OPENAI_API_KEY",
        "vision": True,
        # В Chat Completions инструменты требуют reasoning_effort "none".
        # Для Responses API уровень по умолчанию выбирает effort_for().
        "effort": "none",
    },
    "anthropic": {
        "title": "Claude",
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "api_key_env": "ANTHROPIC_API_KEY",
        "vision": True,
        "max_tokens": 16000,
        # Рассуждения у Claude Opus 5.5 не выключаются; low — самый быстрый ответ.
        "effort": "low",
    },
    "ollama": {
        "title": "Ollama (без интернета)",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "temperature": 0.3,
        # Без «размышлений»: быстрее отвечает. Для моделей вроде qwen3 Ollama переводит
        # reasoning_effort "none" в think=false (docs/api/openai-compatibility в репозитории ollama).
        "extra_body": {"reasoning_effort": "none"},
    },
    "opencode_go": {
        "title": "OpenCode Go",
        "base_url": opencode.GO,
        "model": opencode.FAST,
        "api_key_env": "OPENCODE_API_KEY",
    },
    "opencode_zen": {
        "title": "OpenCode Models",
        "base_url": opencode.MODELS,
        "model": opencode.ULTRA,
        "api_key_env": "OPENCODE_API_KEY",
    },
}


class LlmConfig(_Section):
    """Нейросеть: профиль провайдера и лимиты агента."""

    enabled: bool = Field(True, description="false — фразы, которых нет в командах, не обрабатываются")
    auto_screen: bool = Field(True, description="Прикладывать текущий экран к каждой реплике для модели")
    live_view: Literal["auto", "tree", "image"] = Field(
        "auto", description="Экран в Live — снимки по необходимости, только элементы или всегда со снимком"
    )
    profile: str = Field("deepseek", description="Какой профиль из profiles использовать")
    profiles: dict[str, LlmProfile] = Field(
        default_factory=lambda: {name: LlmProfile(**data) for name, data in DEFAULT_LLM_PROFILES.items()}
    )
    max_steps: int = Field(15, ge=1, le=50, description="Сколько раз агент может обратиться к нейросети")
    timeout: float = Field(120, ge=10, le=600, description="Общий лимит на одну задачу, секунды")
    request_timeout: float = Field(30, ge=5, le=300, description="Лимит на один запрос, секунды")
    retries: int = Field(2, ge=0, le=5, description="Повторы при ошибках сети, таймаутах и 429")
    history: int = Field(10, ge=0, le=50, description="Сколько последних обменов помнить")
    reset_after: float = Field(300, ge=0, description="Через сколько секунд тишины забыть разговор")

    @model_validator(mode="before")
    @classmethod
    def _legacy_zen(cls, data: Any) -> Any:
        # Раньше даже «profile: opencode_zen» без модели означало бесплатный доступ.
        # Не начинаем тратить баланс, пока пользователь сам не выберет платную модель.
        if isinstance(data, dict) and data.get("profile") == "opencode_zen":
            profiles = data.get("profiles") or {}
            if isinstance(profiles, dict):
                zen = profiles.get("opencode_zen") or {}
                if isinstance(zen, dict) and "model" not in zen:
                    old = {**zen, "model": "deepseek-v4-flash-free"}
                    return {**data, "profiles": {**profiles, "opencode_zen": old}}
        return data

    @field_validator("profiles", mode="before")
    @classmethod
    def _merge_default_profiles(cls, value: Any) -> Any:
        """Встроенные профили + настройки пользователя поверх них."""
        if value is not None and not isinstance(value, dict):
            return value
        merged = {name: dict(data) for name, data in DEFAULT_LLM_PROFILES.items()}
        for name, data in (value or {}).items():
            merged[name] = {**merged.get(name, {}), **(data or {})}
        zen = merged["opencode_zen"]
        if zen["base_url"] in ("https://opencode.ai/zen/v1", "https://opencode.ai/zen/v1/"):
            zen["base_url"] = opencode.MODELS
            if zen["title"] == "OpenCode Zen":
                zen["title"] = "OpenCode Models"
        return merged

    @model_validator(mode="after")
    def _profile_exists(self) -> LlmConfig:
        if self.profile not in self.profiles:
            raise ValueError(f"профиль «{self.profile}» не найден; есть: {', '.join(self.profiles)}")
        return self

    @property
    def active(self) -> LlmProfile:
        """Выбранный профиль."""
        return self.profiles[self.profile]

    def only_screen_changed(self, previous: LlmConfig) -> bool:
        """Можно продолжить Live с тем же провайдером и историей разговора."""
        return self != previous and self == previous.model_copy(
            update={"auto_screen": self.auto_screen, "live_view": self.live_view}
        )

    @property
    def screen_mode(self) -> str:
        """Что получит выбранная модель вместе с репликой с ПК или телефона."""
        if not self.enabled:
            return "off"
        if not self.auto_screen:
            return "request"
        return "image" if self.active.vision else "text"

    @property
    def live_screen_mode(self) -> str:
        mode = self.screen_mode
        return "text" if mode == "image" and self.live_view == "tree" else mode


class UiConfig(_Section):
    """Интерфейс: окна, тема, оверлей, быстрый чат."""

    enabled: bool = Field(True, description="false — консольный режим без окон")
    theme: Literal["dark", "light"] = "dark"
    accent: str = Field("#7c6cff", pattern=r"^#[0-9a-fA-F]{6}$", description="Акцентный цвет, #rrggbb")
    overlay: bool = Field(True, description="Оверлей внизу экрана: что услышал и что делает")
    overlay_style: Literal["classic", "orb"] = Field(
        "classic",
        description="Оформление оверлея: classic — плашка, orb — сфера, которая отзывается на голос",
    )
    overlay_keep: bool = Field(
        False, description="Итог голосовой команды остаётся в оверлее до следующей фразы (или клика)"
    )
    quick_chat_key: str = Field("ctrl+alt+enter", description="Окно для команды текстом")
    start_minimized: bool = Field(False, description="При запуске сразу свернуться в трей")


class LoggingConfig(_Section):
    """Логи и журнал действий."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    dir: Path = Path("logs")
    file: str = "assistant.log"
    journal: str = "actions.jsonl"


class AppConfig(_Section):
    """Вся конфигурация ассистента."""

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    matcher: MatcherConfig = Field(default_factory=MatcherConfig)
    commands: CommandsConfig = Field(default_factory=CommandsConfig)
    apps: AppsConfig = Field(default_factory=AppsConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def base_dir(self) -> Path:
        """Папка, относительно которой разрешаются пути из конфига."""
        return self._base_dir

    def resolve(self, path: Path | str) -> Path:
        """Превращает путь из конфига в абсолютный (относительно папки конфига)."""
        path = Path(path)
        return path if path.is_absolute() else self._base_dir / path

    @property
    def wake_words(self) -> list[str]:
        """Имя ассистента вместе с вариантами написания."""
        return [self.general.name, *self.general.name_variants]


def format_validation_error(path: Path, error: ValidationError) -> str:
    """Делает понятный текст из ошибки pydantic."""
    lines = [f"Ошибки в {path.name}:"]
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "(корень)"
        if item["type"] == "extra_forbidden":
            lines.append(f"  {where}: неизвестный параметр (опечатка?)")
        else:
            lines.append(f"  {where}: {item['msg']}")
    return "\n".join(lines)


def load_env(env_path: Path) -> None:
    """Переменные из .env в окружение процесса.

    Значения из .env важнее одноимённых переменных окружения Windows: ключ, сохранённый
    в настройках, должен работать, даже если в системе задан другой (например, старый).
    """
    values = {name: value for name, value in dotenv_values(env_path).items() if value is not None}
    for name, value in values.items():
        if os.environ.get(name, value) != value:
            log.info("%s берётся из %s, а не из переменных окружения", name, env_path.name)
    os.environ.update(values)


def migrate_text(text: str) -> str:
    """Текст config.yaml, в котором строки из примера прежней версии заменены новыми.

    Меняется только строка целиком, как её записал пример (OLD_EXAMPLE_LINES): своё значение
    пользователя остаётся; переводы строк — как были.
    """
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        if body in OLD_EXAMPLE_LINES:
            lines[index] = OLD_EXAMPLE_LINES[body] + line[len(body) :]
    return "".join(lines)


def migrate(path: Path) -> str:
    """Читает config.yaml и сохраняет его с заменами migrate_text, если они есть.

    Файл заменяется целиком (через временный рядом): если записать не вышло, прежний остаётся как
    был, а замены действуют до следующего запуска — их же применяет и сохранение настроек.

    Returns:
        Текст конфига после замен.
    """
    with path.open(encoding="utf-8", newline="") as file:  # переводы строк файла не меняются
        text = file.read()
    fixed = migrate_text(text)
    if fixed != text:
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="") as file:
                file.write(fixed)
            os.replace(temporary, path)
            log.info("%s: настройки из примера прежней версии обновлены", path.name)
        except OSError as exc:
            log.warning("Не удалось обновить %s: %s", path.name, exc)
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
    return fixed


def load_config(path: Path) -> AppConfig:
    """Загружает config.yaml и переменные из .env рядом с ним.

    Если config.yaml нет, он создаётся копированием config.example.yaml.

    Raises:
        ConfigError: файл не читается или содержит ошибки.
    """
    path = path.resolve()
    base_dir = path.parent
    env_path = base_dir / ENV_FILE
    if env_path.exists():
        load_env(env_path)

    if not path.exists():
        example = base_dir / EXAMPLE_FILE
        if example.exists():
            shutil.copyfile(example, path)
            log.info("Создан %s из %s", path.name, example.name)
        else:
            log.warning("%s не найден, используются настройки по умолчанию", path.name)
            config = AppConfig()
            config._base_dir = base_dir
            return config

    try:
        data = YAML(typ="safe", pure=True).load(migrate(path)) or {}
    except (OSError, YAMLError) as exc:
        raise ConfigError(f"Не удалось прочитать {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: на верхнем уровне должен быть словарь разделов")

    try:
        config = AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(format_validation_error(path, exc)) from exc
    config._base_dir = base_dir
    return config
