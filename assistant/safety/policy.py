"""Политика безопасности: можно ли выполнить действие с данными аргументами.

Вся логика допуска собрана здесь. Базовый уровень риска задаётся при регистрации
действия, а правила ниже могут повысить его в зависимости от аргументов.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel

from assistant.actions.files import resolve_user_path
from assistant.actions.registry import Action, ActionError, Risk
from assistant.live.access import LiveAccess


class Verdict(StrEnum):
    """Решение политики."""

    ALLOW = "allow"
    CONFIRM = "confirm"
    FORBID = "forbid"


@dataclass(frozen=True)
class Decision:
    """Решение политики с пояснением для пользователя и журнала."""

    verdict: Verdict
    reason: str = ""
    # Обязательный вопрос нельзя пропустить даже в режиме прямого управления с телефона.
    required_question: str = ""


def _close_app_rule(args: BaseModel) -> Decision | None:
    """Принудительное завершение процесса может потерять несохранённые данные."""
    if getattr(args, "force", False):
        return Decision(Verdict.CONFIRM, "принудительное завершение программы")
    return None


# Команды PowerShell и cmd, которые не выполняются даже с подтверждением.
# Список блокирует известные опасные операции, но не изолирует произвольные скрипты.
# [^|;&\n]* — в пределах одной команды конвейера.
SHELL_DENYLIST: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), what)
    for pattern, what in (
        (r"\bformat(\.com)?\s+[a-z]:", "форматирование диска"),
        (r"\b(format-volume|clear-disk|initialize-disk|remove-partition)\b", "разметка диска"),
        (r"\bdiskpart\b", "разметка дисков"),
        (r"\b(del|erase|rd|rmdir)\b[^|;&\n]*\s/s\b", "рекурсивное удаление"),
        (r"\b(remove-item|ri|rm|rmdir|rd|del|erase)\b[^|;&\n]*\s-r(ecurse)?\b", "рекурсивное удаление"),
        (r"\bdirectory\]::delete\b", "удаление папки"),
        (r"\breg(\.exe)?\s+delete\b", "удаление из реестра"),
        (r"\bremove-item(property)?\b[^|;&\n]*\bhk(lm|cu|cr|u|cc)\b", "удаление из реестра"),
        (r"\bbcdedit\b", "правка загрузчика"),
        (r"\bvssadmin\b", "теневые копии"),
        (r"\bwbadmin\b[^|;&\n]*\bdelete\b", "удаление резервных копий"),
        (r"\bcipher\b[^|;&\n]*\s/w\b", "затирание диска"),
        (r"\bsdelete\b", "безвозвратное удаление"),
        (r"\b(powershell|pwsh)(\.exe)?\b[^|;&\n]*\s-(e|ec|enc|encodedcommand)\b", "скрытая команда"),
    )
)


_SHUTDOWN = Decision(Verdict.CONFIRM, required_question="Выключить компьютер?")
_RESTART = Decision(Verdict.CONFIRM, required_question="Перезагрузить компьютер?")
_SHELL_RESTART = re.compile(
    r"\brestart-computer\b|\bshutdown(?:\.exe)?\b[^|;&\n]*?[-/](?:r|g)\b|\.reboot\s*\(",
    re.IGNORECASE,
)
_SHELL_SHUTDOWN = re.compile(
    r"\b(?:stop-computer|win32shutdown(?:tracker)?|exitwindowsex|initiatesystemshutdown(?:ex)?[aw]?)\b"
    r"|\bshutdown(?:\.exe)?\b[^|;&\n]*?[-/](?:s|sg|p)\b"
    r"|\.shutdown\s*\(",
    re.IGNORECASE,
)


def shell_rule(command: str, *, live: bool = False) -> Decision | None:
    """Одинаковая проверка для инструмента и ввода в распознанном терминале Live."""
    for pattern, what in SHELL_DENYLIST:
        if pattern.search(command):
            return Decision(Verdict.FORBID, f"опасная команда: {what}")
    if _SHELL_SHUTDOWN.search(command):
        return _SHUTDOWN
    if live and _SHELL_RESTART.search(command):
        return _RESTART
    return None


def _write_file_rule(args: BaseModel) -> Decision | None:
    """Перезапись существующего файла — только с подтверждения."""
    try:
        exists = resolve_user_path(str(getattr(args, "path", ""))).exists()
    except ActionError:
        return None  # путь пустой: действие само сообщит об ошибке
    return Decision(Verdict.CONFIRM, "файл уже существует и будет перезаписан") if exists else None


# Правила, зависящие от аргументов: имя действия → функция, возвращающая решение или None.
_ARG_RULES: dict[str, Callable[[BaseModel], Decision | None]] = {
    "close_app": _close_app_rule,
    "write_file": _write_file_rule,
}

_SEVERITY = {Verdict.ALLOW: 0, Verdict.CONFIRM: 1, Verdict.FORBID: 2}


class SafetyPolicy:
    """Оценивает действия перед выполнением.

    Args:
        forbidden_actions: имена действий, запрещённых настройками.
        confirm_powershell: запрашивать подтверждение PowerShell для команд с ПК.
        live_access: режим подтверждений только при выполнении задач Live.
    """

    def __init__(
        self,
        forbidden_actions: Iterable[str] = (),
        *,
        confirm_powershell: bool = False,
        live_access: LiveAccess | None = None,
    ) -> None:
        self._forbidden = frozenset(forbidden_actions)
        self.confirm_powershell = confirm_powershell
        self.live_access = live_access or LiveAccess()

    def base_risk(self, action: Action, *, confirm_powershell: bool | None = None) -> Risk:
        """Риск до проверки аргументов, общий для исполнителя и редактора команд."""
        if action.name in self._forbidden or action.risk is Risk.FORBIDDEN:
            return Risk.FORBIDDEN
        if action.name == "run_shell":
            ask = self.confirm_powershell if confirm_powershell is None else confirm_powershell
            if ask:
                return Risk.CONFIRM
        return action.risk

    def evaluate(
        self, action: Action, args: BaseModel, *, confirm_powershell: bool | None = None, live: bool = False
    ) -> Decision:
        """Возвращает самое строгое из решений по уровню риска и по правилам аргументов."""
        risk = self.base_risk(action, confirm_powershell=confirm_powershell)
        if risk is Risk.FORBIDDEN:
            return Decision(Verdict.FORBID, "действие запрещено")
        if action.name == "shutdown":
            return _SHUTDOWN
        if live and action.name == "restart":
            return _RESTART
        decision = Decision(Verdict.CONFIRM if risk is Risk.CONFIRM else Verdict.ALLOW)
        if action.name == "run_shell":
            extra = shell_rule(str(getattr(args, "command", "")), live=live)
        else:
            rule = _ARG_RULES.get(action.name)
            extra = rule(args) if rule else None
        if extra and (extra.required_question or _SEVERITY[extra.verdict] > _SEVERITY[decision.verdict]):
            return extra
        return decision
