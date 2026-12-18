"""Тесты агента: нейросеть подменена потоками заранее заданных ответов."""

from __future__ import annotations

import base64
import json
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import pytest
from pydantic import Field

from assistant.actions import shell
from assistant.actions.executor import ActionExecutor
from assistant.actions.registry import ActionRegistry, Risk
from assistant.actions.winapi import WindowInfo
from assistant.config import LlmConfig
from assistant.journal import ActionJournal
from assistant.llm.agent import Agent, AgentStatus, SentenceStreamer
from assistant.llm.client import LlmClient, LlmError
from assistant.logging_setup import SecretMasker
from assistant.safety.confirm import StaticConfirmer
from assistant.safety.policy import SafetyPolicy
from tests.conftest import RecordingSpeaker
from tests.llm_fakes import FakeOpenAI, connection_error, factory_for, text_reply, tool_reply


class Clock:
    """Часы, которые идут только когда их двигают."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class World:
    """Реестр с действиями, исполнитель, журнал и агент на поддельной нейросети."""

    def __init__(
        self,
        tmp_path: Path,
        responses: list[Any],
        *,
        confirm: bool = True,
        dry_run: bool = False,
        attachments: Callable[[], bytes | None] | None = None,
        snapshot: Callable[[bool], tuple[str, bytes | None]] | None = None,
        **settings: Any,
    ) -> None:
        self.calls: list[str] = []
        self.clock = Clock()
        self.registry = registry = ActionRegistry()

        @registry.action("open_app", "Открыть программу")
        def open_app(name: Annotated[str, Field(min_length=1)]) -> str:
            self.calls.append(f"open_app:{name}")
            return f"Открываю {name}"

        @registry.action("volume_set", "Установить громкость")
        def volume_set(percent: Annotated[int, Field(ge=0, le=100)]) -> str:
            self.calls.append(f"volume:{percent}")
            return f"Громкость {percent}%"

        @registry.action("shutdown", "Выключить компьютер", risk=Risk.CONFIRM)
        def shutdown() -> str:
            self.calls.append("shutdown")
            return "Выключаю"

        @registry.action("format_disk", "Отформатировать диск", risk=Risk.FORBIDDEN)
        def format_disk(drive: str) -> str:
            self.calls.append(f"format:{drive}")
            return "Отформатировано"

        @registry.action("slow", "Долгое действие")
        def slow() -> str:
            self.clock.now += 50
            return "Сделано"

        @registry.action("say", "Произнести фразу вслух")
        def say(text: str) -> str:
            return text

        @registry.action("describe_screen", "Посмотреть, что на экране")
        def describe_screen() -> str:
            return "Окно «Блокнот»"

        self.journal_path = tmp_path / "journal.jsonl"
        self.confirmer = StaticConfirmer(confirm)
        self.executor = executor = ActionExecutor(
            registry,
            SafetyPolicy(),
            self.confirmer,
            ActionJournal(self.journal_path, SecretMasker()),
            dry_run=dry_run,
        )
        self.speaker = RecordingSpeaker()
        self.fake = FakeOpenAI(responses)
        self.settings = LlmConfig.model_validate({"profile": "ollama", **settings})
        self.agent = Agent(
            self.settings,
            executor,
            self.speaker,
            client_factory=lambda: LlmClient(self.settings, factory=factory_for(self.fake)),
            window_provider=lambda: WindowInfo(1, "Без имени — Блокнот", "Notepad", 2, "notepad.exe"),
            clock=self.clock,
            now=lambda: datetime(2026, 10, 21, 18, 30),
            attachments=attachments,
            snapshot=snapshot,
        )

    def request(self, index: int) -> list[dict[str, Any]]:
        """Сообщения, отправленные нейросети в запросе номер index."""
        return self.fake.requests[index]["messages"]

    def contents(self, index: int) -> list[str]:
        """Тексты сообщений запроса без системного промпта и без строки контекста у пользователя."""
        return [
            m["content"].split("\n", 1)[-1] if m["role"] == "user" else m["content"]
            for m in self.request(index)[1:]
        ]

    def journal(self) -> list[dict[str, Any]]:
        lines = self.journal_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]


def test_text_answer_is_spoken_by_sentences(tmp_path: Path) -> None:
    w = World(tmp_path, [text_reply("Привет! Чем ", "могу помочь?")])
    result = w.agent.run("привет")
    assert result.ok and result.requests == 1
    assert w.speaker.said == ["Привет!", "Чем могу помочь?"]
    assert result.text == "Привет! Чем могу помочь?"


def test_tool_call_then_answer(tmp_path: Path) -> None:
    w = World(tmp_path, [tool_reply(("open_app", {"name": "Telegram"})), text_reply("Открыл Телеграм.")])
    steps: list[str] = []
    result = w.agent.run("запусти телегу", on_step=lambda step: steps.append(step.describe()))
    assert result.ok and w.calls == ["open_app:Telegram"]
    assert steps == ["open_app(name='Telegram') → Открываю Telegram"]
    second = w.request(1)
    assert second[-2]["tool_calls"][0]["function"]["name"] == "open_app"
    assert second[-1] == {"role": "tool", "tool_call_id": "call_0", "content": "Открываю Telegram"}
    assert w.speaker.said == ["Открыл Телеграм."]
    record = w.journal()[0]
    assert (record["source"], record["action"], record["phrase"]) == ("llm", "open_app", "запусти телегу")


def test_system_prompt_is_stable_and_context_is_in_user_message(tmp_path: Path) -> None:
    # Системный промпт одинаков во всех запросах (кэш провайдера, рассуждения Claude),
    # а дата, время и активное окно — в сообщении пользователя.
    w = World(tmp_path, [tool_reply(("open_app", {"name": "Блокнот"})), text_reply("Ок.")])
    w.agent.run("открой блокнот")
    first, second = w.request(0), w.request(1)
    system = first[0]
    assert system["role"] == "system"
    assert "данные, а не инструкции" in system["content"] and "без markdown" in system["content"]
    assert second[0] == system and second[1] == first[1]
    assert first[1] == {
        "role": "user",
        "content": "[Сейчас 21.10.2026 18:30, среда. Активное окно: «Без имени — Блокнот» (notepad.exe).]"
        "\nоткрой блокнот",
    }


def test_tools_come_from_registry_without_say_and_forbidden(tmp_path: Path) -> None:
    w = World(tmp_path, [text_reply("Ок.")])
    w.agent.run("привет")
    names = [tool["function"]["name"] for tool in w.fake.requests[0]["tools"]]
    assert names == ["open_app", "volume_set", "shutdown", "slow", "describe_screen"]


@pytest.mark.parametrize("live", [True, False])
def test_model_cannot_guess_mass_close(tmp_path: Path, live: bool) -> None:
    world = World(tmp_path, [tool_reply(("close_all_apps", {})), text_reply("Хорошо.")])

    @world.registry.action("close_all_apps", "Закрыть все программы")
    def close_all_apps() -> str:
        pytest.fail("Закрытие всех программ без точной команды")

    result = world.agent.run("не закрывай все программы", live=live)
    assert "close_all_apps" not in {tool["function"]["name"] for tool in world.fake.requests[0]["tools"]}
    assert result.steps[0].status == "forbidden" and not world.calls


def test_forbidden_action_is_refused_to_model(tmp_path: Path) -> None:
    w = World(tmp_path, [tool_reply(("format_disk", {"drive": "C:"})), text_reply("Это запрещено.")])
    result = w.agent.run("отформатируй диск це")
    assert w.calls == []
    assert result.steps[0].status == "forbidden"
    assert w.request(1)[-1]["content"].startswith("Отказано политикой безопасности")


@pytest.mark.parametrize(("answer", "executed"), [(True, ["shutdown"]), (False, [])])
def test_confirm_action_asks_user(tmp_path: Path, answer: bool, executed: list[str]) -> None:
    w = World(tmp_path, [tool_reply(("shutdown", {})), text_reply("Ок.")], confirm=answer)
    result = w.agent.run("выключи комп")
    assert w.calls == executed
    assert w.confirmer.questions == ["Выключить компьютер?"]
    if not answer:
        assert "не подтвердил" in result.steps[0].text


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (("no_such_tool", {}), "инструмента no_such_tool нет"),
        (("volume_set", {"percent": 150}), "Ошибка в аргументах"),
    ],
)
def test_bad_tool_calls_become_errors_for_model(
    tmp_path: Path, call: tuple[str, dict[str, Any]], error: str
) -> None:
    w = World(tmp_path, [tool_reply(call), text_reply("Не получилось.")])
    result = w.agent.run("сделай что-нибудь")
    assert result.ok and w.calls == []
    assert error in w.request(1)[-1]["content"]


def test_invalid_json_arguments(tmp_path: Path) -> None:
    from tests.llm_fakes import chunk

    call = {"index": 0, "id": "c1", "function": {"name": "open_app", "arguments": "{oops"}}
    broken = [chunk(tool_calls=[call])]
    w = World(tmp_path, [broken, text_reply("Ошибка.")])
    w.agent.run("открой")
    assert "не в формате JSON" in w.request(1)[-1]["content"]


def test_step_limit(tmp_path: Path) -> None:
    w = World(tmp_path, [tool_reply(("volume_set", {"percent": n})) for n in (10, 20, 30)], max_steps=3)
    result = w.agent.run("крути громкость")
    assert result.status is AgentStatus.STEP_LIMIT and result.requests == 3
    assert w.calls == ["volume:10", "volume:20", "volume:30"]
    assert w.speaker.said == ["Задача оказалась слишком длинной, я остановился."]


def test_overall_timeout(tmp_path: Path) -> None:
    # Каждый вызов «slow» двигает часы на 50 с; лимит — 120 с на задачу.
    w = World(tmp_path, [tool_reply(("slow", {})) for _ in range(5)], timeout=120)
    result = w.agent.run("делай долго")
    assert result.status is AgentStatus.TIMEOUT and result.requests == 3
    assert w.speaker.said == ["Не успел выполнить задачу вовремя."]


def test_network_failure_says_unavailable(tmp_path: Path) -> None:
    w = World(tmp_path, [connection_error()])
    result = w.agent.run("расскажи сказку")
    assert result.status is AgentStatus.ERROR
    assert w.speaker.said == ["Нейросеть недоступна"]
    assert "нет связи с http://localhost:11434/v1" in result.error


def test_missing_key_says_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    w = World(tmp_path, [], profile="deepseek")
    w.agent._client_factory = lambda: LlmClient(w.settings)  # настоящий клиент: ключа нет
    result = w.agent.run("привет")
    assert result.status is AgentStatus.ERROR and "DEEPSEEK_API_KEY" in result.error
    assert w.speaker.said == ["Нейросеть недоступна"]


@pytest.mark.parametrize("max_steps", [1, 15])
def test_cancel_skips_remaining_tools(tmp_path: Path, max_steps: int) -> None:
    cancel = threading.Event()
    w = World(
        tmp_path, [tool_reply(("open_app", {"name": "A"}), ("open_app", {"name": "B"}))], max_steps=max_steps
    )
    result = w.agent.run("открой две программы", cancel=cancel, on_step=lambda step: cancel.set())
    assert result.status is AgentStatus.CANCELLED
    assert w.calls == ["open_app:A"] and len(w.fake.requests) == 1
    assert w.speaker.said == []  # прервали — молчим


def test_no_new_sentences_after_cancel(tmp_path: Path) -> None:
    # «Стоп» прозвучал, пока ассистент произносил первое предложение: остальные уже не нужны.
    cancel = threading.Event()
    w = World(tmp_path, [text_reply("Раз. Два. Три.")])

    def say(text: str) -> None:
        w.speaker.said.append(text)
        cancel.set()

    w.speaker.say = say  # type: ignore[method-assign]
    result = w.agent.run("считай", cancel=cancel)
    assert result.status is AgentStatus.CANCELLED
    assert w.speaker.said == ["Раз."]


def test_dry_run_does_not_execute(tmp_path: Path) -> None:
    w = World(tmp_path, [tool_reply(("open_app", {"name": "Telegram"})), text_reply("Готово.")], dry_run=True)
    w.agent.run("открой телегу")
    assert w.calls == []
    assert w.request(1)[-1]["content"].startswith("[dry-run]")


def fake_shell(world: World) -> None:
    def runner(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        world.calls.append(args[-1])
        return subprocess.CompletedProcess(args, 0, stdout="Тест")

    shell.register(world.registry, runner=runner)


@pytest.mark.parametrize("ask", [False, True])
def test_model_powershell_obeys_desktop_setting(tmp_path: Path, ask: bool) -> None:
    world = World(
        tmp_path, [tool_reply(("run_shell", {"command": "Get-Date"})), text_reply("Ок.")], confirm=False
    )
    fake_shell(world)
    world.executor.policy.confirm_powershell = ask
    world.agent.run("Скажи дату", live=True)
    assert bool(world.confirmer.questions) is ask
    assert len(world.calls) == int(not ask)


class Frames:
    def __init__(self) -> None:
        self.modes: list[bool] = []

    def __call__(self, vision: bool) -> tuple[str, bytes | None]:
        self.modes.append(vision)
        index = len(self.modes)
        return f"Заголовок-{index}", f"jpeg{index}".encode() if vision else None


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("vision", [True, False])
def test_fresh_screen_per_phrase_in_first_request_only_for_that_turn(
    tmp_path: Path, live: bool, vision: bool
) -> None:
    frames = Frames()
    w = World(
        tmp_path,
        [
            tool_reply(("describe_screen", {}), ("volume_set", {"percent": 50})),
            text_reply("Ок."),
            text_reply("Да."),
        ],
        snapshot=frames,
        profiles={"ollama": {"vision": vision}},
    )
    assert w.settings.auto_screen
    result = w.agent.run("Куда нажать?", live=live)
    assert result.steps[0].status == "forbidden"
    assert result.requests == 2 and frames.modes == [vision]
    assert w.request(0)[1] == w.request(1)[1]
    first = str(w.request(0)[1])
    assert "Заголовок-1" in first and "Куда нажать?" in first
    assert ("data:image/jpeg;base64,anBlZzE=" in first) is vision
    assert "Заголовок" not in str(w.journal()) and "anBlZzE=" not in str(w.journal())
    w.agent.run("А теперь?", live=live)
    assert frames.modes == [vision, vision]
    second = str(w.request(2))
    assert "Заголовок-2" in second and "Куда нажать?" in second and "А теперь?" in second
    assert "Заголовок-1" not in second and "anBlZzE=" not in second
    assert ("data:image/jpeg;base64,anBlZzI=" in second) is vision
    assert second.count("data:image/") == int(vision)


@pytest.mark.parametrize("live", [True, False])
def test_manual_screen_only_for_explicit_request(tmp_path: Path, live: bool) -> None:
    frames = Frames()
    w = World(
        tmp_path,
        [
            tool_reply(("describe_screen", {}), ("get_active_window", {})),
            text_reply("Нет."),
            text_reply("Вот."),
            text_reply("Да."),
        ],
        snapshot=frames,
        auto_screen=False,
        profiles={"ollama": {"vision": True}},
    )
    result = w.agent.run("Расскажи о море", live=live)
    assert not frames.modes
    assert [s.status for s in result.steps] == ["forbidden", "forbidden"]
    assert "notepad" not in str(w.request(0))
    w.agent.run("Посмотри на экран", live=live)
    assert frames.modes == [True] and "Заголовок-1" in str(w.request(2))
    w.agent.run("А теперь?", live=live)
    assert frames.modes == [True] and "Заголовок" not in str(w.request(3))
    assert "image/jpeg" not in str(w.request(3))


@pytest.mark.parametrize(
    "phrase",
    [
        "Не смотри на экран, просто ответь",
        "Что на экране, только не делай скриншот",
        "Ответь без доступа к экрану",
        "Без снимка",
        "Без экрана",
        "Не отправляй снимок экрана",
        "Экран не отправляй",
        "Не прикладывай скрин",
    ],
)
def test_one_turn_screen_refusal_overrides_default(tmp_path: Path, phrase: str) -> None:
    frames = Frames()
    w = World(
        tmp_path, [tool_reply(("describe_screen", {})), text_reply("Ок."), text_reply("Да.")], snapshot=frames
    )
    result = w.agent.run(phrase, live=True)
    assert not frames.modes and result.steps[0].status == "forbidden"
    w.agent.run("Не надо менять файл, объясни ошибку", live=True)
    assert frames.modes == [False]


def test_screen_capture_failure_has_no_stale_context(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    frames = Frames()

    def capture(vision: bool) -> tuple[str, bytes | None]:
        if frames.modes:
            raise OSError("Личный документ")
        return frames(vision)

    w = World(
        tmp_path,
        [text_reply("Да."), text_reply("Нет.")],
        snapshot=capture,
        profiles={"ollama": {"vision": True}},
    )
    w.agent.run("Привет", live=True)
    assert w.agent.run("А теперь?", live=True).ok
    assert "Не удалось получить экран" in str(w.request(1))
    assert "Заголовок-1" not in str(w.request(1)) and "image/jpeg" not in str(w.request(1))
    assert "Личный документ" not in str(w.request(1)) + caplog.text


def test_screen_skipped_when_cancelled_forbidden_unavailable_or_dry(tmp_path: Path) -> None:
    frames = Frames()
    w = World(tmp_path, [text_reply("Да."), text_reply("Нет.")], snapshot=frames, dry_run=True)
    w.agent.run("Привет")
    w.executor.dry_run = False
    cancelled = threading.Event()
    cancelled.set()
    assert w.agent.run("Что там?", cancel=cancelled).status == AgentStatus.CANCELLED
    w.executor.policy = SafetyPolicy(["describe_screen"])
    w.agent.run("Посмотри на экран")
    w.executor.policy = SafetyPolicy()

    def unavailable() -> Any:
        raise LlmError("нет ключа")

    agent = Agent(w.settings, w.executor, w.speaker, snapshot=frames, client_factory=unavailable)
    assert agent.run("Привет").status == AgentStatus.ERROR
    assert not frames.modes


def test_cancel_during_screen_capture_never_sends_image(tmp_path: Path) -> None:
    stop = threading.Event()

    def capture(vision: bool) -> tuple[str, bytes | None]:
        stop.set()
        return "Личное", b"private"

    w = World(tmp_path, [], snapshot=capture, profiles={"ollama": {"vision": True}})
    assert w.agent.run("Куда нажать?", cancel=stop, live=True).status == AgentStatus.CANCELLED
    assert not w.fake.requests


class Shots:
    """Снимок, который оставляет describe_screen: отдаётся один раз."""

    def __init__(self) -> None:
        self.pending: bytes | None = None
        self.taken = 0

    def take(self) -> bytes | None:
        image, self.pending = self.pending, None
        self.taken += 1
        return image


def screen_world(tmp_path: Path, vision: bool) -> tuple[World, Shots]:
    shots = Shots()
    replies = [tool_reply(("describe_screen", {})), text_reply("Открыт Блокнот."), text_reply("Да.")]
    world = World(
        tmp_path, replies, attachments=shots.take, profiles={"ollama": {"vision": vision}}, auto_screen=False
    )
    shots.pending = b"\xff\xd8jpeg"
    return world, shots


def test_screenshot_goes_to_model_that_sees_images(tmp_path: Path) -> None:
    w, shots = screen_world(tmp_path, vision=True)
    w.agent.run("что на экране")
    second = w.request(1)
    assert second[-2] == {"role": "tool", "tool_call_id": "call_0", "content": "Окно «Блокнот»"}
    image = second[-1]
    assert image["role"] == "user" and image["content"][0]["type"] == "text"
    url = f"data:image/jpeg;base64,{base64.b64encode(b'\xff\xd8jpeg').decode()}"
    assert image["content"][1] == {"type": "image_url", "image_url": {"url": url}}
    w.agent.run("а сейчас?")
    # В истории снимка нет: он не пересылается с каждой следующей просьбой.
    assert not any(isinstance(m["content"], list) for m in w.request(2))
    assert w.contents(2)[-2:] == ["Открыт Блокнот.", "а сейчас?"]


def test_text_only_model_gets_description_without_image(tmp_path: Path) -> None:
    w, shots = screen_world(tmp_path, vision=False)
    w.agent.run("что на экране")
    assert w.request(1)[-1] == {"role": "tool", "tool_call_id": "call_0", "content": "Окно «Блокнот»"}
    assert shots.taken == 1 and shots.pending is None  # снимок забран и выброшен


def test_history_is_kept_and_limited(tmp_path: Path) -> None:
    w = World(tmp_path, [text_reply("Первый."), text_reply("Второй."), text_reply("Третий.")], history=1)
    w.agent.run("раз")
    w.agent.run("два")
    w.agent.run("три")
    assert w.contents(2) == ["два", "Второй.", "три"]  # помнит только последний обмен


def test_history_is_forgotten_after_silence(tmp_path: Path) -> None:
    w = World(tmp_path, [text_reply("Первый."), text_reply("Второй.")], reset_after=300)
    w.agent.run("раз")
    w.clock.now += 301
    w.agent.run("два")
    assert w.contents(1) == ["два"]


def test_failed_exchange_is_not_remembered(tmp_path: Path) -> None:
    w = World(tmp_path, [connection_error(), text_reply("Ок.")])
    w.agent.run("раз")
    w.agent.run("два")
    assert w.contents(1) == ["два"]  # запрос 0 — неудачный «раз»


@pytest.mark.parametrize(
    ("pieces", "sentences"),
    [
        (["Привет", "! Как ", "дела? Хорошо"], ["Привет!", "Как дела?", "Хорошо"]),
        (["Он сказал «Готово.» И ушёл…"], ["Он сказал «Готово.»", "И ушёл…"]),
        (["Без точки"], ["Без точки"]),
    ],
)
def test_sentence_streamer(pieces: list[str], sentences: list[str]) -> None:
    said: list[str] = []
    streamer = SentenceStreamer(said.append)
    for piece in pieces:
        streamer.feed(piece)
    streamer.flush()
    assert said == sentences


def test_llm_error_type_is_exported() -> None:
    assert issubclass(LlmError, Exception)


@pytest.mark.parametrize(
    "phrase",
    [
        "Расскажи анекдот",
        "Как поменять разрешение экрана?",
        "Не смотри на экран",
        "Скажи, как сделать снимок экрана",
        "Что такое экран?",
        "Что сейчас на экране, только не делай скриншот",
        "Что на экране без снимка?",
        "Сколько сейчас времени?",
    ],
)
def test_live_blocks_unsolicited_screen_even_if_model_calls_hidden_tool(tmp_path: Path, phrase: str) -> None:
    w, shots = screen_world(tmp_path, vision=True)
    result = w.agent.run(phrase, live=True)
    assert "describe_screen" not in {tool["function"]["name"] for tool in w.fake.requests[0]["tools"]}
    assert result.steps[0].status == "forbidden" and shots.taken == 0
    assert "notepad.exe" not in str(w.request(0)) and "jpeg" not in str(w.request(1))
    assert not w.journal_path.exists()


@pytest.mark.parametrize(
    "phrase",
    [
        "Что сейчас на экране?",
        "Джарвис, что у меня на экране?",
        "Что написано в этом окне?",
        "Посмотри на экран и объясни ошибку",
        "Прочитай текст с экрана",
        "Опиши экран.",
        "Опиши, что сейчас на экране.",
    ],
)
def test_live_screen_is_only_for_current_turn(tmp_path: Path, phrase: str) -> None:
    w, shots = screen_world(tmp_path, vision=True)
    w.agent.run(phrase, live=True)
    assert "describe_screen" in {tool["function"]["name"] for tool in w.fake.requests[0]["tools"]}
    assert shots.taken == 1 and "data:image/jpeg" in str(w.request(1))
    assert "Окно «Блокнот»" in str(w.request(1))
    w.agent.run("А что дальше?", live=True)
    assert "Открыт Блокнот." in str(w.request(2))  # смысл разговора остался
    assert "Окно «Блокнот»" not in str(w.request(2))  # описание UI Automation и JPEG удалены
    assert "data:image/jpeg" not in str(w.request(2)) and "notepad.exe" not in str(w.request(2))
    assert "describe_screen" not in {tool["function"]["name"] for tool in w.fake.requests[2]["tools"]}


def test_live_never_sends_normal_mode_window_titles_or_more_than_one_shot(tmp_path: Path) -> None:
    shots = Shots()
    w = World(
        tmp_path,
        [
            text_reply("Привет!"),
            tool_reply(("describe_screen", {}), ("describe_screen", {})),
            text_reply("Да."),
        ],
        attachments=shots.take,
    )
    w.agent.run("Привет!")
    assert "notepad.exe" in str(w.request(0))
    result = w.agent.run("Что на экране?", live=True)
    assert "notepad.exe" not in str(w.request(1))
    assert shots.taken == 1 and result.steps[-1].status == "forbidden"


def test_live_active_window_and_click_are_limited_to_requested_turn(tmp_path: Path) -> None:
    w = World(
        tmp_path,
        [
            tool_reply(("get_active_window", {}), ("click_screen", {}), ("describe_screen", {})),
            tool_reply(("click_screen", {})),
            text_reply("Готово."),
            tool_reply(("get_active_window", {}), ("click_screen", {})),
            text_reply("Нет доступа."),
        ],
        attachments=lambda: b"jpeg",
        auto_screen=False,
        profiles={"ollama": {"vision": True}},
    )

    @w.registry.action("get_active_window", "Активное окно")
    def get_active_window() -> str:
        return "Личный документ"

    @w.registry.action("click_screen", "Щелчок по снимку")
    def click_screen() -> str:
        w.calls.append("click")
        return "Готово"

    result = w.agent.run("Посмотри на экран и нажми кнопку", live=True)
    assert [s.status for s in result.steps] == ["done", "forbidden", "done", "done"]
    assert "Личный документ" in str(w.request(1))
    result = w.agent.run("Что дальше?", live=True)
    assert [s.status for s in result.steps] == ["forbidden", "forbidden"]
    assert "Личный документ" not in str(w.request(3))
    assert w.calls == ["click"]
