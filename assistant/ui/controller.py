"""Всё, что умеет интерфейс: состояние, настройки, нейросеть, голос, команды, окна.

UiController вызывают окна (через Api), трей и горячие клавиши. Окна он трогает через
WindowHost, поэтому pywebview ему не нужен и его можно проверить тестами.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import webbrowser
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import ValidationError

from assistant import __version__
from assistant.actions.registry import ActionError
from assistant.audio.sounds import SOUND_RATE, alarm_chime
from assistant.autostart import Autostart
from assistant.commands.editor import CommandEditor, EditorError, action_catalog
from assistant.commands.loader import Command, CommandStore
from assistant.config import AppConfig, LlmConfig, LlmProfile
from assistant.frozen import external_launch
from assistant.history import FILTERS, PAGE, History
from assistant.llm import reasoning
from assistant.llm.client import LlmError, resolve_api_key
from assistant.llm.providers import (
    CUSTOM_KEY_ENV,
    CUSTOM_PROFILE,
    build_profile,
    check_connection,
    list_models,
    provider_info,
    with_profile,
)
from assistant.timers import Alarm, Alarms
from assistant.tts.yandex_tts import KEY_URL as YANDEX_KEY_URL
from assistant.ui.activity import Activity
from assistant.ui.confirm import UiConfirmer
from assistant.ui.events import EventBus
from assistant.ui.overlay import OverlayController
from assistant.ui.settings import (
    TTS_KEY_ENVS,
    Choices,
    SettingsError,
    SettingsStore,
    check_key,
    live_access_view,
    needs_restart,
    settings_view,
    ui_view,
)
from assistant.updates import RELEASES_PAGE, Release, UpdateError, Updater, release_view

if TYPE_CHECKING:
    from assistant.actions.executor import ActionExecutor
    from assistant.llm.agent import Agent
    from assistant.phone.server import PhoneServer
    from assistant.pipeline import Pipeline
    from assistant.stt.whisper_stt import WhisperSTT
    from assistant.tts.base import SpeechQueue

log = logging.getLogger(__name__)

WINDOWS = ("main", "overlay", "chat")
MAIN_MIN = (880, 600)  # наименьший размер главного окна
PREVIEW_TEXT = "Привет! Я {name}. Так звучит мой голос."
# Названия движков озвучки в сообщениях: «голосом OpenAI».
ENGINE_TITLES = {
    "piper": "Piper", "silero": "Silero", "edge": "Microsoft", "sapi": "Windows", "openai": "OpenAI",
    "yandex": "Яндекса",
}  # fmt: skip
ENGINE_ERROR_PREFIXES = ("OpenAI: ", "Yandex SpeechKit: ", "edge-tts: ")  # с чего начинаются их ошибки


class WindowHost(Protocol):
    """Окна, которыми управляет контроллер (pywebview; в тестах — подделка)."""

    def show(self, name: str) -> None: ...

    def hide(self, name: str) -> None: ...

    def visible(self, name: str) -> bool: ...

    def minimize(self) -> None: ...

    def toggle_maximize(self) -> None: ...

    def resize_main(self, width: int, height: int) -> None: ...

    def set_overlay_style(self, style: str) -> None: ...

    def overlay_glass(self) -> bool: ...

    def overlay_glass_next(self) -> bool: ...

    def sender(self, name: str) -> Callable[[str], None]: ...

    def quit(self) -> None: ...


class VoiceHandle(Protocol):
    """Запущенный голос (VoiceRuntime из main.py)."""

    loop: Any  # VoiceLoop
    capture: Any  # MicrophoneCapture: level
    confirmer: Any  # VoiceConfirmer или None
    wake_word: bool
    stt: WhisperSTT | None


def _first_error(exc: ValidationError) -> str:
    """Понятный текст первой ошибки pydantic."""
    message = str(exc.errors()[0].get("msg", exc))
    return message.removeprefix("Value error, ")


def open_in_shell(path: Path) -> None:
    """Открывает файл или папку программой по умолчанию."""
    if sys.platform == "win32":
        with external_launch():
            os.startfile(path)  # type: ignore[attr-defined]
    else:
        log.info("Открыть %s можно только в Windows", path)


class UiController:
    """Всё, что умеет интерфейс: состояние, настройки, нейросеть, голос, окна.

    Args:
        config: текущий конфиг (обновляется при сохранении настроек).
        store: чтение и запись config.yaml и .env.
        pipeline: конвейер фраз.
        executor: исполнитель действий (dry-run меняется на лету).
        commands: команды из YAML.
        make_agent: создаёт агента нейросети, когда её включают в настройках.
        speech: озвучка или None.
        volume: громкость системы (VolumeController).
        bus: события окнам.
        activity: текущая и последние команды.
        confirmer: подтверждение кнопками и голосом.
        log_file: файл лога.
        journal_file: журнал действий.
        force_dry_run: dry-run включён аргументом --dry-run и из настроек не выключается.
        hotkeys_paused: пока установлено, глобальные сочетания не срабатывают.
        alarms: таймеры и напоминания (их запускает start_alarms, когда окна готовы).
        autostart: ярлык автозапуска (переключатель в настройках); None — переключателя нет.
        updater: обновления из релизов на GitHub; None — без них.
    """

    def __init__(
        self,
        *,
        config: AppConfig,
        store: SettingsStore,
        pipeline: Pipeline,
        executor: ActionExecutor,
        commands: CommandStore,
        make_agent: Callable[[LlmConfig], Agent],
        speech: SpeechQueue | None,
        volume: Any,
        bus: EventBus,
        activity: Activity,
        confirmer: UiConfirmer,
        log_file: Path,
        journal_file: Path,
        force_dry_run: bool = False,
        hotkeys_paused: threading.Event | None = None,
        alarms: Alarms | None = None,
        autostart: Autostart | None = None,
        updater: Updater | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.pipeline = pipeline
        self.executor = executor
        self.commands = commands
        self._make_agent = make_agent
        self.speech = speech
        if speech is not None:
            speech.on_failure = self._speech_failed
        self._volume = volume
        self.bus = bus
        self.activity = activity
        self.confirmer = confirmer
        self._log_file = log_file
        self._journal_file = journal_file
        self._history = History(journal_file)
        self._force_dry_run = force_dry_run
        self.hotkeys_paused = hotkeys_paused or threading.Event()
        self.alarms = alarms
        self.autostart = autostart
        self.updater = updater
        self._release: Release | None = None  # найденная новая версия
        self._update: dict[str, Any] = {
            "checked": False,  # в этом запуске GitHub уже ответил
            "checking": False,
            "installing": False,
            "step": "",
            "progress": None,
            "error": "",
        }
        self._update_check = threading.Lock()  # проверка при запуске и кнопка — не вместе
        self.host: WindowHost | None = None
        self.phone: PhoneServer | None = None
        self.prepare_phone: Callable[[], None] | None = None
        self._phone_lock = threading.Lock()
        self._cancel_restore = threading.Event()
        self._phone_problem = ""
        self.voice: VoiceHandle | None = None
        self.voice_loading = False  # голос ещё загружается (Whisper — несколько секунд)
        self.voice_problem = ""
        self.voice_broken = False  # голос пробовали запустить, но не вышло (окна предложат перезапуск)
        self.voice_step = ""  # что делается, пока голос загружается: «Скачиваю модель Vosk: 40% …»
        self.voice_fraction: float | None = None  # доля сделанного; None — неизвестна
        self._voice_state = "off"
        self._paused = False
        self._busy = False  # выполняется задача или ассистент говорит: кнопка микрофона — «Стоп»
        self._meter = False
        self._resize_seq = 0
        self._resize_lock = threading.Lock()
        self._stopped = threading.Event()
        self.restart_requested = False
        self.restart_pending = False
        self.startup_issues: list[str] = []  # команды, пропущенные при запуске
        self._early_alarms: list[str] = []  # сработали до того, как главное окно загрузилось
        self._alarms_lock = threading.Lock()
        # Что ещё сделать при изменениях (их подставляет UiApp).
        self.on_state: Callable[[dict[str, Any]], None] | None = None
        self.on_chat_key: Callable[[str], None] | None = None
        self.on_commands: Callable[[], None] | None = None
        self.on_commands_written: Callable[[], None] | None = None  # редактор сам записал паки
        self.on_alarm: Callable[[str], None] | None = None  # уведомление в трее
        self.on_update: Callable[[str], None] | None = None  # уведомление в трее о новой версии
        self.editor = CommandEditor(commands, executor.registry, lambda: pipeline.matcher)
        pipeline.on_stop.append(self._stopped_by_user)
        pipeline.live.select(config.voice.live_mode)
        pipeline.live.on_change = lambda view: self.bus.emit("live_task", view)
        pipeline.live.on_interrupt = self._live_interrupt
        self.overlay = OverlayController(
            show=self._show_overlay,
            hide=self._hide_overlay,
            enabled=lambda: self.config.ui.overlay,
            keep=lambda: self.config.ui.overlay_keep,
        )

    # --- Состояние -------------------------------------------------------------------

    def window_ready(self, name: str) -> None:
        """Страница окна загрузилась: с этого момента ей шлются события."""
        if self.host is None or name not in WINDOWS:
            return
        first = not self.bus.attached(name)
        self.bus.attach(name, self.host.sender(name))
        if name == "overlay":
            self._overlay_event(self.overlay.visible)
        if not first or name != "main":
            return
        if self.startup_issues:
            self.bus.emit(
                "commands", {"count": len(self.commands.commands), "issues": self.startup_issues}, to=["main"]
            )
        with self._alarms_lock:
            early, self._early_alarms = self._early_alarms, []
        for text in early:
            self.bus.emit("toast", {"kind": "alarm", "text": text}, to=["main"])

    def state(self) -> dict[str, Any]:
        """Состояние для окон (тип AppState в ui/src/lib/types.ts)."""
        config, voice = self.config, self.voice
        return {
            "name": config.general.name.capitalize(),
            "version": __version__,
            "phone_enabled": bool(self.phone and self.phone.enabled),
            "live_task": self.pipeline.live.snapshot(),
            **live_access_view(config.general.live_access),
            "voice": {
                "enabled": voice is not None,
                "state": self._voice_state if voice is not None else "off",
                "paused": voice is not None and voice.loop.paused,
                "live": voice is not None and voice.loop.live,
                "live_timeout": config.voice.live_timeout,
                "wake_word": voice is not None and voice.wake_word,
                "push_to_talk_key": config.voice.push_to_talk_key if config.voice.push_to_talk else "",
                "stop_key": config.voice.stop_key,
                "loading": self.voice_loading,
                "problem": self.voice_problem,
                "failed": self.voice_broken,
                "step": self.voice_step,
                "progress": self.voice_fraction,
            },
            "busy": self.busy(),
            "llm": self._llm_summary(),
            "dry_run": self.executor.dry_run,
            "volume": self._volume_state(),
            "recent": self.activity.recent,
            "scenarios": self.scenarios(),
            "timers": [alarm.as_dict() for alarm in self.alarms.active()] if self.alarms else [],
            "update": self.update_view(),
            "ui": ui_view(config),
        }

    def push_state(self) -> None:
        """Рассылает окнам состояние целиком."""
        state = self.state()
        self.bus.emit("state", state)
        if self.on_state is not None:
            self.on_state(state)

    def _llm_summary(self) -> dict[str, Any]:
        llm = self.config.llm
        profile = llm.active
        mode = llm.live_screen_mode if self.voice and self.voice.loop.live else llm.screen_mode
        problem = ""
        try:
            resolve_api_key(llm.profile, profile)
        except LlmError:
            problem = "Нужен ключ API — вставьте его в настройках"
        if llm.profile == "opencode_zen" and profile.model.endswith("-free"):
            problem = "Старая модель недоступна. Для подписки выберите OpenCode Go"
        return {
            "enabled": llm.enabled and self.pipeline.agent is not None,
            "screen_mode": "off" if self.executor.dry_run else mode,
            "profile": llm.profile,
            "title": profile.title or llm.profile,
            "model": profile.model,
            "ready": not problem,
            "problem": problem,
        }

    def _volume_state(self) -> dict[str, Any]:
        try:
            return {"percent": self._volume.get(), "muted": self._volume.is_muted()}
        except Exception:  # не Windows или нет устройства вывода
            return {"percent": None, "muted": None}

    def scenarios(self) -> list[dict[str, Any]]:
        """Команды из нескольких шагов без слотов — их можно запустить кнопкой на главной."""
        items = []
        for command in self.commands.commands:
            if len(command.steps) < 2 or command.slots or not command.phrases or "{" in command.phrases[0]:
                continue
            phrase = command.phrases[0]
            items.append(
                {
                    "id": command.id,
                    "title": phrase[:1].upper() + phrase[1:],
                    "phrase": phrase,
                    "steps": len(command.steps),
                }
            )
        return items

    # --- Обновления -------------------------------------------------------------------

    def update_view(self) -> dict[str, Any]:
        """Обновления для окон (тип UpdateState в ui/src/lib/types.ts).

        supported — программа обновляется сама (собранный exe); из исходников новая версия
        только показывается, а обновляют её git pull и uv sync.
        """
        return {
            "supported": self.updater is not None and self.updater.supported,
            "version": self.updater.current if self.updater is not None else __version__,
            "release": release_view(self._release),
            **self._update,
        }

    def update_check(self) -> dict[str, Any]:
        """«Проверить сейчас»: спрашивает GitHub о новой версии."""
        if self.updater is None:
            self._update["error"] = "Проверка обновлений недоступна"
        else:
            self._check_updates()
        return self.update_view()

    def check_updates_on_start(self) -> None:
        """После запуска, не чаще раза в сутки: новая версия — уведомление в окне и в трее."""
        updater = self.updater
        if updater is None or not self.config.general.check_updates or not updater.due():
            return
        release = self._check_updates()
        if release is None:
            return
        how = "Обновить можно на главной." if updater.supported else "Обновите исходники: git pull и uv sync."
        text = f"Вышла новая версия Джарвиса — {release.version}. {how}"
        self.bus.emit("toast", {"kind": "info", "text": text}, to=["main"])
        if self.on_update is not None:
            self.on_update(text)

    def _check_updates(self) -> Release | None:
        updater = self.updater
        if updater is None or self._update["installing"] or not self._update_check.acquire(blocking=False):
            return self._release  # уже проверяем (или ставим обновление)
        try:
            self._update.update(checking=True, error="")
            self._emit_update()
            try:
                self._release = updater.check()
                self._update["checked"] = True
            except UpdateError as exc:
                log.info("Обновления: %s", exc)
                self._update["error"] = f"Не удалось проверить обновления: {exc}"
            finally:
                self._update["checking"] = False
            self._emit_update()
            return self._release
        finally:
            self._update_check.release()

    def update_install(self) -> dict[str, Any]:
        """«Обновить»: скачивает установщик и запускает его, а программа закрывается."""
        release = self._release
        if (
            self.updater is None
            or not self.updater.supported
            or release is None
            or self._update["installing"]
        ):
            return self.update_view()
        self._update.update(installing=True, error="", step="Готовлю обновление", progress=None)
        self._emit_update()
        self._background(self._install_update, self.updater, release, name="update-install")
        return self.update_view()

    def _install_update(self, updater: Updater, release: Release) -> None:
        try:
            installer = updater.download(release, _UpdateOut(self))
            self.update_progress("Ставлю обновление — Джарвис перезапустится сам")
            updater.install(installer)
        except Exception as exc:
            log.warning("Обновление не удалось: %s", exc, exc_info=not isinstance(exc, UpdateError))
            self._update.update(
                installing=False, error=f"Обновление не удалось: {exc}", step="", progress=None
            )
            self._emit_update()
            return
        self.quit()  # установщик ждёт, пока программа выйдет, и запускает новую версию

    def update_progress(self, text: str, fraction: float | None = None) -> None:
        """Ход скачивания обновления: строка и доля сделанного."""
        self._update.update(step=text, progress=fraction)
        self._emit_update()

    def update_open_page(self) -> None:
        """«Что нового»: страница релиза в браузере."""
        url = self._release.page if self._release is not None else RELEASES_PAGE
        with external_launch():
            webbrowser.open(url)

    def _emit_update(self) -> None:
        self.bus.emit("update", self.update_view(), to=["main"])

    # --- Голос -----------------------------------------------------------------------

    def start_phone(self) -> None:
        """При старте ждём голос и сохранённый LAN-адрес. Другую сеть сами не выбираем."""
        address = self.config.general.phone_address
        if self.phone is not None and address:
            self._background(self._restore_phone, address, name="phone-restore")

    def _restore_phone(self, address: str) -> None:
        phone = self.phone
        if phone is None:
            return
        try:
            while not self._cancel_restore.is_set():
                if not self.voice_loading and any(
                    a["address"] == address for a in phone.status()["addresses"]
                ):
                    if self.prepare_phone is not None:
                        self.prepare_phone()
                    with self._phone_lock:
                        if self._cancel_restore.is_set() or self._stopped.is_set() or phone.enabled:
                            return
                        phone.enable(address)
                    self.push_state()
                    return
                self._cancel_restore.wait(1)
        except Exception as exc:
            if not self._cancel_restore.is_set():
                log.warning("Не удалось восстановить доступ с телефона", exc_info=True)
                self._phone_problem = (
                    str(exc) if isinstance(exc, ValueError) else "Не удалось восстановить доступ"
                )

    def phone_control(self, action: str, address: str = "") -> dict[str, Any] | None:
        """QR выдаём в ответ на нажатие в главном окне, не в общих событиях и настройках."""
        phone = self.phone
        if phone is None:
            return None

        def status() -> dict[str, Any]:
            result = phone.status()
            result["confirm_actions"] = self.config.general.confirm_phone_actions
            result["screen_mode"] = "off" if self.executor.dry_run else self.config.llm.screen_mode
            result["saved_address"] = self.config.general.phone_address
            if self._phone_problem and not result["enabled"]:
                result["error"] = self._phone_problem
            return result

        try:
            image = ""
            if action == "enable":
                if self.prepare_phone is not None:
                    self.prepare_phone()
                with self._phone_lock:
                    if not self._stopped.is_set():
                        self._cancel_restore.set()
                        phone.enable(address)
                        try:
                            self._apply(self.store.set_phone_address(address))
                        except Exception:
                            phone.disable()
                            raise
                        self._phone_problem = ""
            elif action in ("disable", "forget"):
                self._cancel_restore.set()
                with self._phone_lock:
                    phone.disable(forget=action == "forget")
                    self._phone_problem = ""
                    if self.config.general.phone_address:
                        self._apply(self.store.set_phone_address(""))
            elif action in ("ask", "direct"):
                with self._phone_lock:
                    if phone.enabled or self.config.general.phone_address:
                        raise ValueError("Чтобы изменить подтверждения, сначала отключите доступ с телефона")
                    self._apply(self.store.set_phone_confirmation(action == "ask"))
            elif action == "qr":
                image = phone.issue_qr()
            elif action == "cancel":
                phone.access.cancel()
            elif action == "stop":
                phone.interrupt()
            elif action != "status":
                raise ValueError("Неизвестное действие")
            result = status()
            if action in ("enable", "disable", "forget"):
                self.push_state()
            if image:
                result["qr"] = image
            return result
        except (ValueError, SettingsError) as exc:
            return {**status(), "error": str(exc)}
        except Exception:
            log.exception("Не удалось изменить доступ с телефона")
            return {**status(), "error": "Не удалось изменить доступ. Проверьте журнал на ПК."}

    def voice_progress(self, text: str, fraction: float | None = None) -> None:
        """Ход загрузки голоса (скачивание моделей и библиотек): главная показывает его под заголовком."""
        self.voice_step, self.voice_fraction = text, fraction
        self.bus.emit("voice_progress", {"text": text, "fraction": fraction}, to=["main"])

    def attach_voice(self, voice: VoiceHandle) -> None:
        """Голос запущен (он загружается в фоне после появления окон)."""
        self.voice = voice
        self.voice_loading = False
        self.voice_problem = ""
        self.voice_broken = False
        self.voice_step, self.voice_fraction = "", None
        self._voice_state = "idle"
        self.confirmer.voice = voice.confirmer
        self.push_state()

    def voice_failed(self, problem: str) -> None:
        """Голос запустить не удалось: окна покажут почему."""
        self.voice_loading = False
        self.voice_problem = problem
        self.voice_broken = True
        self.voice_step, self.voice_fraction = "", None
        self.push_state()

    def on_voice_state(self, state: str) -> None:
        """Голосовой цикл сменил состояние (VoiceStatus)."""
        self._voice_state = state
        self.bus.emit("voice", {"state": state, "detail": ""})
        self.overlay.voice_state(state)
        paused = self.voice is not None and self.voice.loop.paused
        if paused != self._paused:
            self._paused = paused
            self.push_state()

    def voice_pause(self, paused: bool) -> dict[str, Any]:
        if self.voice is not None:
            self.voice.loop.set_paused(paused)
        return self.state()

    def toggle_pause(self) -> None:
        """Пауза из трея."""
        if self.voice is not None:
            self.voice.loop.set_paused(not self.voice.loop.paused)

    def voice_listen(self) -> None:
        if self.voice is not None:
            self.voice.loop.push_to_talk()

    def live_mode(self, mode: str) -> bool:
        session = self.pipeline.live
        previous = session.mode
        if not session.select(mode):
            return False
        try:
            self._apply(self.store.set_live_mode(mode))
        except SettingsError as exc:
            session.select(previous)
            self.bus.emit("toast", {"kind": "error", "text": " ".join(exc.errors)}, to=["main"])
            return False
        return True

    def live_control(self, request: str, action: str, index: int, text: str) -> bool:
        return self.pipeline.live.control(request, action, index=index, text=text)

    def _live_interrupt(self, action: str) -> None:
        if action in ("stop", "steer", "pause"):
            self.confirmer.cancel_all()
        if self.speech:
            self.speech.stop()

    def voice_live(self, enabled: bool) -> None:
        """Диалог запускается только по явной команде. Выход прерывает и текущую задачу."""
        if self.voice is None:
            return
        if enabled:
            if not self.busy() and not self.voice.loop.paused:
                self.voice.loop.start_live()
        elif self.voice.loop.live:
            self.voice_stop()

    def voice_stop(self, *, from_overlay: bool = False) -> None:
        """Кнопка «Стоп» или шар. Шар убираем сразу, даже если на нём остался только итог."""
        if not from_overlay or self.overlay.active or self.busy() or (self.voice and self.voice.loop.live):
            log.info("Стоп кнопкой в окне")
            self.pipeline.stop()
        if from_overlay:
            self.overlay.hide_now()

    def busy(self) -> bool:
        """Есть что остановить: выполняется задача (в том числе из текста) или ассистент говорит."""
        speech = self.speech
        return self.pipeline.busy or (speech is not None and speech.speaking)

    def _stopped_by_user(self) -> None:
        """Ассистента остановили (кнопка, Ctrl+Alt+Q, «стоп»): вопросы «да/нет» снимаются, оверлей
        показывает «Остановлено»."""
        if self.phone is not None:
            self.phone.interrupt()
        self.confirmer.cancel_all()
        self.bus.emit("stopped", {})
        self.overlay.stopped()

    def _show_overlay(self) -> None:
        """Окно оверлея показывается, а страница узнаёт об этом: сфера проигрывает появление."""
        self._host_call("show", "overlay")
        self._overlay_event(True)

    def _hide_overlay(self) -> None:
        """Страница проигрывает уход, окно прячется (сфера — когда уход доигран)."""
        self._overlay_event(False)
        self._host_call("hide", "overlay")

    def _overlay_event(self, visible: bool) -> None:
        """Окно оверлея показано или прячется; glass — окно смешивается с рабочим столом по альфа-
        каналу (сфера рисует полупрозрачные внешнее кольцо и карточку, иначе — непрозрачные).

        Спрятанной странице glass — каким окно будет при следующем показе: она заранее готовит сферу
        к появлению такой, какой та появится.
        """
        host = self.host
        glass = host is not None and (host.overlay_glass() if visible else host.overlay_glass_next())
        self.bus.emit("overlay", {"visible": visible, "glass": glass}, to=["overlay"])

    def overlay_dismiss(self) -> None:
        """При открытом микрофоне Live нельзя скрыть индикатор, оставив запись включённой."""
        if self.voice is not None and self.voice.loop.live:
            self.voice_stop(from_overlay=True)
        else:
            self.overlay.hide_now()

    def level_meter(self, on: bool) -> None:
        self._meter = on

    def pump(self, interval: float = 0.07) -> None:
        """В своём потоке: уровень микрофона — индикатору в настройках и волне в оверлее,
        «занят ли ассистент» — кнопке микрофона на главной (речь заканчивается без событий)."""
        while not self._stopped.wait(interval):
            busy = self.busy()
            if busy != self._busy:
                self._busy = busy
                self.bus.emit("busy", {"busy": busy}, to=["main"])
            voice = self.voice
            if voice is None:
                continue
            targets = [
                name for name, on in (("main", self._meter), ("overlay", self.overlay.listening)) if on
            ]
            if targets:
                self.bus.emit("level", {"value": round(float(voice.capture.level), 3)}, to=targets)

    # --- Команды ---------------------------------------------------------------------

    def send_text(self, text: str) -> None:
        """Команда текстом из быстрого чата: выполняется в фоне, ход — событиями."""
        phrase = " ".join(text.split())[:1000]
        if phrase:
            task = self.pipeline.live.current
            if task and task.active and not self.pipeline.is_stop(phrase):
                self.pipeline.live.control(task.request, "steer", text=phrase)
                return
            self._background(self._run_text, phrase, name="ui-text")

    def _run_text(self, phrase: str) -> None:
        self.activity.begin(phrase, "text")
        try:
            voice = self.voice
            result = self.pipeline.handle_text(
                phrase, "text", self.confirmer.for_source("text"), live=voice is not None and voice.loop.live
            )
        except Exception:
            log.exception("Ошибка при выполнении «%s»", phrase)
            self.activity.failed(phrase, "text", "Ошибка — подробности в логе")
            return
        self.activity.finish(result, "text")

    def run_scenario(self, command_id: str) -> None:
        """Кнопка сценария на главной."""
        command = next((c for c in self.commands.commands if c.id == command_id), None)
        if command is not None:
            self._background(self.run_command, command, "text", name="ui-scenario")

    def run_command(self, command: Command, source: str) -> None:
        """Выполняет команду без фразы (сценарий или горячая клавиша команды)."""
        phrase = command.phrases[0] if command.phrases else command.id
        self.activity.begin(phrase, source)
        try:
            result = self.pipeline.run_command(command, source, self.confirmer.for_source(source))
        except Exception:
            log.exception("Ошибка в команде %s", command.id)
            self.activity.failed(phrase, source, "Ошибка — подробности в логе")
            return
        self.activity.finish(result, source)

    def confirm_answer(self, question_id: str, yes: bool) -> None:
        self.confirmer.answer(question_id, yes)

    def reload_commands(self, announce: bool = True) -> dict[str, Any]:
        """Перечитывает команды (кнопка, трей или изменение файлов).

        announce=False — после сохранения в редакторе: он сам показывает итог.
        """
        result = self.commands.reload()
        self.pipeline.reload_commands(self.commands.commands)
        issues = [str(issue) for issue in result.issues]
        if self.on_commands is not None:
            self.on_commands()
        if announce:
            self.bus.emit("commands", {"count": len(result.commands), "issues": issues})
        self.push_state()
        return {"count": len(result.commands), "issues": issues}

    # --- Редактор команд -------------------------------------------------------------

    def commands_tree(self) -> dict[str, Any]:
        """Раздел «Команды»: паки с командами и какой из них свой."""
        return {"packs": self.editor.tree(), "user_file": self.editor.user_file}

    def actions(self) -> list[dict[str, Any]]:
        """Действия для шагов команды: описание, группа и JSON-схема параметров."""
        return action_catalog(self.executor.registry, self.executor.policy)

    def command_get(self, file: str, command_id: str) -> dict[str, Any]:
        """Команда для формы редактора."""
        try:
            return {"ok": True, "errors": [], **self.editor.command(file, command_id)}
        except EditorError as exc:
            return {"ok": False, "errors": exc.errors}

    def command_save(self, file: str, original_id: str, form: Any) -> dict[str, Any]:
        """Сохраняет команду (своя — на месте, встроенная — копией в свой пак)."""
        try:
            command_id = self.editor.save(file, original_id, form if isinstance(form, Mapping) else {})
        except EditorError as exc:
            return {"ok": False, "errors": exc.errors, "id": original_id, **self.commands_tree()}
        self._commands_written()
        return {"ok": True, "errors": [], "id": command_id, **self.commands_tree()}

    def command_delete(self, file: str, command_id: str) -> dict[str, Any]:
        """Удаляет свою команду."""
        try:
            self.editor.delete(file, command_id)
        except EditorError as exc:
            return {"ok": False, "errors": exc.errors, **self.commands_tree()}
        self._commands_written()
        return {"ok": True, "errors": [], **self.commands_tree()}

    def command_test(self, text: str, form: Any, original_id: str) -> dict[str, Any]:
        """«Проверить фразу»: какая команда сработает, с какой оценкой и слотами."""
        draft = form if isinstance(form, Mapping) else None
        return self.editor.test_phrase(" ".join(text.split())[:500], draft, original_id)

    def command_run(self, form: Any, phrase: str) -> dict[str, Any]:
        """«Выполнить»: черновик команды выполняется сразу, ход — как у обычной команды."""
        try:
            command, slots, text = self.editor.prepare_run(form if isinstance(form, Mapping) else {}, phrase)
        except EditorError as exc:
            return {"ok": False, "errors": exc.errors}
        self._background(self._run_draft, command, slots, text, name="ui-draft")
        return {"ok": True, "errors": []}

    def _run_draft(self, command: Command, slots: dict[str, Any], phrase: str) -> None:
        self.activity.begin(phrase, "text")
        try:
            result = self.pipeline.run_command(
                command, "text", self.confirmer.for_source("text"), slots, phrase
            )
        except Exception:
            log.exception("Ошибка в черновике команды %s", command.id)
            self.activity.failed(phrase, "text", "Ошибка — подробности в логе")
            return
        self.activity.finish(result, "text")

    def _commands_written(self) -> None:
        if self.on_commands_written is not None:
            self.on_commands_written()
        self.reload_commands(announce=False)

    # --- Таймеры и напоминания --------------------------------------------------------

    def start_alarms(self) -> None:
        """Запускает таймеры, когда окна готовы: пропущенное за время простоя видно в окне."""
        if self.alarms is None:
            return
        self.alarms.on_fire = self.alarm_fired
        self.alarms.on_change = self.push_state
        self.alarms.start()

    def alarm_fired(self, alarm: Alarm, missed: bool) -> None:
        """Сработал таймер или напоминание: сигнал, голос, уведомление в окне и в трее."""
        message = alarm.message(missed)
        if self.speech is not None:
            self.speech.play_sound(alarm_chime(), SOUND_RATE)
            self.speech.say(message)
        with self._alarms_lock:
            # Пропущенное объявляется при запуске, когда страница окна ещё грузится.
            if not self.bus.attached("main"):
                self._early_alarms.append(message)
            else:
                self.bus.emit("toast", {"kind": "alarm", "text": message})
        if self.on_alarm is not None:
            self.on_alarm(message)

    def timer_cancel(self, alarm_id: str) -> dict[str, Any]:
        """Кнопка × у таймера на главной."""
        if self.alarms is not None and alarm_id:  # без id cancel() снял бы ближайший таймер
            self.alarms.cancel(alarm_id=alarm_id)
        return self.state()

    # --- История ---------------------------------------------------------------------

    def history(self, query: Any) -> dict[str, Any]:
        """Страница «История»: фразы из журнала, новые первыми.

        query: limit, before и before_time (id и время последней показанной фразы),
        filter (all, errors, llm, local), search.
        """
        query = query if isinstance(query, Mapping) else {}
        kind = str(query.get("filter") or "all")
        try:
            limit = int(query.get("limit") or PAGE)
        except (TypeError, ValueError):
            limit = PAGE
        return self._history.query(
            limit=min(max(limit, 1), 200),
            before=str(query.get("before") or ""),
            before_time=str(query.get("before_time") or ""),
            kind=kind if kind in FILTERS else "all",
            search=str(query.get("search") or "")[:200],
        )

    # --- Громкость -------------------------------------------------------------------

    def set_volume(self, percent: Any) -> dict[str, Any]:
        try:
            self._volume.set(round(float(percent)))
        except (ActionError, TypeError, ValueError) as exc:
            log.info("Громкость не изменена: %s", exc)
        return self.state()

    def toggle_mute(self) -> dict[str, Any]:
        try:
            self._volume.set_muted(not self._volume.is_muted())
        except ActionError as exc:
            log.info("Звук не переключён: %s", exc)
        state = self.state()
        self.bus.emit("state", state)
        return state

    # --- Настройки -------------------------------------------------------------------

    def settings(self) -> dict[str, Any]:
        """Настройки для страницы «Настройки»."""
        view = {
            **settings_view(self.config, self.store, self._choices()),
            "restart_pending": self.restart_pending,
        }
        # Автозапуск — ярлык в «Автозагрузке», а не поле config.yaml; None — переключателя нет.
        view["general"]["autostart"] = self.autostart.enabled() if self.autostart is not None else None
        return view

    def _choices(self) -> Choices:
        choices = Choices()
        try:
            from assistant.audio.capture import list_input_devices

            choices.microphones = list_input_devices()
        except Exception:
            log.debug("Список микрофонов недоступен", exc_info=True)
        try:
            from assistant.tts.sapi_tts import voice_names

            choices.sapi_voices = [(name, name) for name in voice_names()]
        except Exception:
            log.debug("Список голосов Windows недоступен", exc_info=True)
        return choices

    def save_settings(self, patch: Any) -> dict[str, Any]:
        """Сохраняет изменения со страницы настроек."""
        if not isinstance(patch, Mapping) or not all(isinstance(v, Mapping) for v in patch.values()):
            return self._save_result(False, ["Неверный формат настроек"])
        patch = {section: dict(values) for section, values in patch.items()}
        autostart = patch.get("general", {}).pop("autostart", None)
        if autostart is not None:
            if self.autostart is None:
                return self._save_result(False, ["Автозапуск здесь недоступен"])
            try:
                self.autostart.set(bool(autostart))
            except OSError as exc:
                return self._save_result(False, [f"Автозапуск: {exc}"])
        patch = {section: values for section, values in patch.items() if values}
        if not patch:
            return self._save_result(True, [])
        try:
            config = self.store.update(patch)
        except SettingsError as exc:
            return self._save_result(False, exc.errors)
        restart = needs_restart(patch)
        self.restart_pending = self.restart_pending or restart
        self._apply(config)
        return self._save_result(True, [], restart)

    def _save_result(self, ok: bool, errors: list[str], restart: bool = False) -> dict[str, Any]:
        return {"ok": ok, "errors": errors, "restart": restart, "settings": self.settings()}

    def _apply(self, config: AppConfig) -> None:
        """Применяет то, что меняется без перезапуска."""
        previous, self.config = self.config, config
        self.executor.dry_run = self._force_dry_run or config.general.dry_run
        self.executor.policy.confirm_powershell = config.general.confirm_powershell
        self.executor.policy.live_access = config.general.live_access
        if self.speech is not None:
            self.speech.volume = config.tts.volume
        if self.voice is not None and config.voice.live_timeout != previous.voice.live_timeout:
            self.voice.loop.set_live_timeout(config.voice.live_timeout)
        if self.pipeline.busy and (
            (previous.llm.auto_screen and not config.llm.auto_screen)
            or config.llm.live_view != previous.llm.live_view
        ):
            # Прекратить и следующие шаги агента с уже приложенным снимком.
            self.pipeline.cancel()
        if self.phone is not None and config.llm != previous.llm:
            if config.llm.only_screen_changed(previous.llm):
                self.phone.refresh_screen()
            else:
                self.phone.interrupt()
        self._apply_llm(config.llm)
        if previous.ui.quick_chat_key != config.ui.quick_chat_key and self.on_chat_key is not None:
            self.on_chat_key(config.ui.quick_chat_key)
        if not config.ui.overlay:
            self.overlay.hide_now()
        elif previous.ui.overlay_keep != config.ui.overlay_keep:
            self.overlay.refresh()
        if previous.ui.overlay_style != config.ui.overlay_style:
            self._host_call("set_overlay_style", config.ui.overlay_style)
            # Окно и страница меняют оформление при следующем показе — оверлей, который держит
            # итог команды, прячется, чтобы этот показ не ждал клика.
            self.overlay.hide_now()
        self.push_state()

    def _apply_llm(self, llm: LlmConfig) -> None:
        agent = self.pipeline.agent
        if not llm.enabled:
            if agent is not None:
                self.pipeline.set_agent(None)
        elif agent is None:
            self.pipeline.set_agent(self._make_agent(llm))
        elif agent.settings != llm:
            agent.reconfigure(llm)

    # --- Нейросеть -------------------------------------------------------------------

    def _llm_request(self, request: Mapping[str, Any]) -> tuple[str, LlmProfile, LlmConfig, str]:
        """Профиль из настроек: имя, профиль, раздел llm с ним и вставленный ключ.

        Raises:
            SettingsError: нет профиля, модели, адреса или ключ не похож на ключ.
        """
        name = str(request.get("profile") or "")
        llm = self.config.llm
        if name not in llm.profiles and name != CUSTOM_PROFILE:
            raise SettingsError([f"Нет профиля нейросети «{name}»"])
        model = str(request.get("model") or "").strip()
        if not model:
            raise SettingsError(["Укажите модель"])
        key = str(request.get("key") or "").strip()
        if key:
            key = check_key(key)
        # Свой сервис без ключа работает без него; с ключом — берёт его из CUSTOM_LLM_API_KEY.
        custom_key = (
            CUSTOM_KEY_ENV if name == CUSTOM_PROFILE and (key or self.store.key(CUSTOM_KEY_ENV)) else ""
        )
        base_url = str(request.get("base_url") or "").strip()
        try:
            profile = build_profile(llm, name, model, base_url, key_env=custom_key)
        except ValidationError as exc:
            raise SettingsError([_first_error(exc)]) from exc
        if "effort" in request:
            choice = request["effort"]
            if choice not in reasoning.OPTIONS.get(name, {}).get(model, ()):
                raise SettingsError(["Для этой модели выбран недоступный уровень рассуждений"])
            profile = profile.model_copy(
                update={"effort_by_model": {**profile.effort_by_model, model: choice}}
            )
        return name, profile, with_profile(llm, name, profile), key

    def llm_test(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Проверка связи с профилем, ещё не сохранённым (ключ — из поля, если вставлен)."""
        try:
            _, _, settings, key = self._llm_request(request)
        except SettingsError as exc:
            return {"ok": False, "text": "", "ms": 0, "error": "; ".join(exc.errors)}
        result = check_connection(settings, api_key=key or None, timeout=self.config.llm.request_timeout)
        return {"ok": result.ok, "text": result.text, "ms": round(result.ms), "error": result.error}

    def llm_models(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Модели, доступные по ключу."""
        try:
            _, _, settings, key = self._llm_request({**request, "model": request.get("model") or "-"})
            models = list_models(settings, api_key=key or None)
        except SettingsError as exc:
            return {"ok": False, "models": [], "error": "; ".join(exc.errors)}
        except LlmError as exc:
            return {"ok": False, "models": [], "error": str(exc)}
        return {"ok": True, "models": models, "error": ""}

    def llm_save(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Сохраняет ключ в .env, профиль в config.yaml и сразу переключает агента."""
        try:
            name, profile, _, key = self._llm_request(request)
            if key:
                self.store.save_key(profile.api_key_env or CUSTOM_KEY_ENV, key)
            fields: dict[str, Any] = {"model": profile.model}
            if "effort" in request:
                fields["effort_by_model"] = {profile.model: profile.effort_by_model[profile.model]}
            if provider_info(name, profile).base_url_editable:
                fields["base_url"] = profile.base_url
            if name == CUSTOM_PROFILE:
                fields.update(title=profile.title, api_key_env=profile.api_key_env)
            config = self.store.update_llm(name, fields)
        except SettingsError as exc:
            return self._save_result(False, exc.errors)
        log.info("Нейросеть: профиль %s, модель %s", name, profile.model)
        agent = self.pipeline.agent
        unchanged = agent is not None and agent.settings == config.llm
        self._apply(config)
        if key and unchanged and agent is not None:
            agent.reconfigure(config.llm)  # профиль тот же, а ключ новый — клиент нужен новый
            if self.phone is not None:
                self.phone.interrupt()
        return self._save_result(True, [])

    def llm_forget_key(self, name: str) -> dict[str, Any]:
        """Удаляет сохранённый ключ профиля."""
        llm = self.config.llm
        env = llm.profiles[name].api_key_env if name in llm.profiles else ""
        if not env and name == CUSTOM_PROFILE:
            env = CUSTOM_KEY_ENV
        if not env:
            return self._save_result(False, ["У этого профиля нет ключа"])
        self.store.forget_key(env)
        self._key_changed(env)  # OpenCode Go и Models используют один ключ
        self.push_state()
        return self._save_result(True, [])

    def open_key_page(self, name: str) -> None:
        """Страница провайдера, где создают ключ (адрес — из списка, а не из окна)."""
        url = provider_info(name, self.config.llm.profiles.get(name)).key_url
        if url:
            with external_launch():
                webbrowser.open(url)

    def _speech_failed(self, engine: str, problem: str) -> None:
        """Выбранный голос не сработал (нет сети или ключа) — пользователь узнаёт, почему звучит другой."""
        title = ENGINE_TITLES.get(engine, engine)
        for prefix in ENGINE_ERROR_PREFIXES:  # «голосом OpenAI: OpenAI: …» — название уже сказано
            problem = problem.removeprefix(prefix)
        text = f"Не удалось озвучить голосом {title}: {problem.rstrip('.')}. Пока говорю запасным голосом"
        self.bus.emit("toast", {"kind": "error", "text": text})

    # --- Ключи голосов ---------------------------------------------------------------

    def tts_save_key(self, engine: str, key: str) -> dict[str, Any]:
        """Сохраняет в .env ключ голоса по ключу (OpenAI — общий с профилем ChatGPT).

        Голос читает ключ при каждой фразе — новый работает сразу, без перезапуска.
        """
        env = TTS_KEY_ENVS.get(engine)
        if env is None:
            return self._save_result(False, [f"У голоса «{engine}» нет ключа"])
        try:
            self.store.save_key(env, key)
        except SettingsError as exc:
            return self._save_result(False, exc.errors)
        log.info("Ключ голоса %s сохранён", engine)
        self._key_changed(env)
        self.push_state()
        return self._save_result(True, [])

    def tts_forget_key(self, engine: str) -> dict[str, Any]:
        """Удаляет сохранённый ключ голоса."""
        env = TTS_KEY_ENVS.get(engine)
        if env is None:
            return self._save_result(False, [f"У голоса «{engine}» нет ключа"])
        self.store.forget_key(env)
        self._key_changed(env)
        self.push_state()
        return self._save_result(True, [])

    def open_tts_key_page(self, engine: str) -> None:
        """Страница, где создают ключ голоса (адрес — из списка, а не из окна)."""
        url = {"openai": provider_info("openai", None).key_url, "yandex": YANDEX_KEY_URL}.get(engine)
        if url:
            with external_launch():
                webbrowser.open(url)

    def _key_changed(self, env: str) -> None:
        """Ключ общий с профилем нейросети (OPENAI_API_KEY) — агенту нужен клиент с новым ключом."""
        agent = self.pipeline.agent
        if agent is not None and self.config.llm.active.api_key_env == env:
            agent.reconfigure(self.config.llm)
            if self.phone is not None:
                self.phone.interrupt()

    # --- Озвучка ---------------------------------------------------------------------

    def preview_voice(self, tts: Mapping[str, Any]) -> None:
        """«Прослушать»: фраза выбранным голосом с выбранной скоростью и громкостью."""
        self._background(self._preview, dict(tts), name="voice-preview")

    def _preview(self, tts: dict[str, Any]) -> None:
        if self.speech is None:
            self.bus.emit("toast", {"kind": "error", "text": "Озвучка выключена или недоступна"})
            return
        try:
            rate = float(tts.get("rate") or 1.0)
            volume = float(tts.get("volume") or 1.0)
            text = PREVIEW_TEXT.format(name=self.config.general.name.capitalize())
            audio, samplerate = self._preview_engine(tts, rate, text)
        except Exception as exc:
            log.warning("Не удалось озвучить пример: %s", exc)
            self.bus.emit("toast", {"kind": "error", "text": f"Не удалось озвучить: {exc}"})
            return
        # Очередь сама умножит на свою громкость — пример звучит с выбранной.
        self.speech.play_sound(audio * (volume / max(self.speech.volume, 0.01)), samplerate)

    def _preview_engine(self, tts: dict[str, Any], rate: float, text: str) -> tuple[Any, int]:
        """Звук примера выбранным в настройках голосом (ещё не сохранённым)."""
        engine = tts.get("engine")
        if engine == "sapi":
            from assistant.tts.sapi_tts import SapiTTS

            return SapiTTS(str(tts.get("sapi_voice") or ""), rate).synthesize(text)
        if engine == "edge":
            from assistant.tts.edge_tts import EdgeTTS

            return EdgeTTS(str(tts.get("edge_voice") or ""), rate).synthesize(text)
        if engine in ("openai", "yandex"):
            from assistant.tts.openai_tts import openai_engine
            from assistant.tts.yandex_tts import YandexTTS

            fields = ("openai_voice", "openai_style", "openai_base_url", "yandex_voice")
            unsaved = {name: str(tts[name]) for name in fields if tts.get(name) is not None}
            chosen = self.config.tts.model_copy(update={**unsaved, "rate": rate})
            if engine == "openai":
                return openai_engine(chosen).synthesize(text)
            return YandexTTS(chosen.yandex_voice, rate).synthesize(text)
        if engine == "silero":
            from assistant.tts.silero_tts import SileroTTS

            silero = self.speech.engine if self.speech is not None else None
            if not isinstance(silero, SileroTTS):
                # Процесс Silero запускается вместе с ассистентом: до перезапуска его ещё нет.
                raise ValueError(
                    "Silero заработает после перезапуска ассистента (при первом запуске "
                    "скачается около 270 МБ)"
                )
            return silero.speak(text, str(tts.get("silero_speaker") or silero.speaker), rate)
        from assistant.tts.piper_tts import PiperTTS

        path = self.config.resolve(str(tts.get("piper_voice") or ""))
        if path.suffix != ".onnx" or not path.exists():
            raise ValueError(f"нет файла голоса {path.name}")
        return PiperTTS(path, rate).synthesize(text)

    # --- Окна ------------------------------------------------------------------------

    def pause_hotkeys(self, paused: bool) -> None:
        if paused:
            self.hotkeys_paused.set()
        else:
            self.hotkeys_paused.clear()

    def window_action(self, window: str, action: str) -> None:
        if self.host is None or window not in WINDOWS:
            return
        if self.phone is not None and window == "main" and action in ("close", "hide", "minimize"):
            self.phone.access.cancel()
        if window == "main" and action == "minimize":
            self.host.minimize()
        elif window == "main" and action == "maximize":
            self.host.toggle_maximize()
        elif action in ("close", "hide"):
            self.host.hide(window)

    def window_resize(self, width: Any, height: Any, seq: Any) -> None:
        """Размер главного окна от уголка изменения размера; устаревшие запросы пропускаются."""
        if self.host is None:
            return
        with self._resize_lock:
            if int(seq) <= self._resize_seq:
                return
            self._resize_seq = int(seq)
            self.host.resize_main(
                max(MAIN_MIN[0], round(float(width))), max(MAIN_MIN[1], round(float(height)))
            )

    def show_main(self) -> None:
        self._host_call("show", "main")

    def toggle_chat(self) -> None:
        """Горячая клавиша быстрого чата: показать (с фокусом на поле ввода) или спрятать."""
        if self.host is None or self.hotkeys_paused.is_set():
            return
        if self.host.visible("chat"):
            self.host.hide("chat")
        else:
            self.host.show("chat")
            self.bus.emit("chat_shown", {}, to=["chat"])

    def open_chat(self) -> None:
        if self.host is not None and not self.host.visible("chat"):
            self.toggle_chat()

    def open_path(self, kind: str) -> None:
        """Открывает config.yaml, лог, журнал или папку команд."""
        paths = {
            "config": self.store.config_path,
            "log": self._log_file,
            "journal": self._journal_file,
            "commands": self.commands.directory,
        }
        path = paths.get(kind)
        if path is None:
            return
        if not path.exists():
            self.bus.emit("toast", {"kind": "info", "text": f"Файла {path.name} пока нет"})
            return
        try:
            open_in_shell(path)
        except OSError as exc:
            self.bus.emit("toast", {"kind": "error", "text": f"Не удалось открыть {path.name}: {exc}"})

    def restart(self) -> None:
        """Перезапуск: окна закрываются, main.py запускает программу заново."""
        self.restart_requested = True
        self.quit()

    def quit(self) -> None:
        """Выход: окна закрываются, webview.start() в main.py возвращается."""
        self.stop()
        self._host_call("quit")

    def stop(self) -> None:
        """Останавливает фоновые потоки контроллера (окна уже закрыты)."""
        self._stopped.set()
        self._cancel_restore.set()
        if self.phone is not None:
            with self._phone_lock:
                self.phone.disable()  # Выход из программы сохраняет выбор на следующий запуск.
        if self.alarms is not None:
            self.alarms.stop()

    def _host_call(self, method: str, *args: Any) -> None:
        if self.host is not None:
            getattr(self.host, method)(*args)

    @staticmethod
    def _background(target: Callable[..., None], *args: Any, name: str) -> None:
        threading.Thread(target=target, args=args, name=name, daemon=True).start()


class _UpdateOut:
    """«Вывод» скачивания обновления: строки и ход загрузки — в состояние обновления."""

    def __init__(self, controller: UiController) -> None:
        self._controller = controller

    def write(self, text: str) -> int:
        for line in text.splitlines():
            if line.strip():
                log.info("%s", line.strip())
                self._controller.update_progress(line.strip())
        return len(text)

    def flush(self) -> None:
        """Буфера нет."""

    def progress(self, text: str, fraction: float | None) -> None:
        self._controller.update_progress(text, fraction)
