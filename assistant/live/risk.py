"""Распознавание рискованных действий и кнопок питания для Live на ПК и телефоне."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from assistant.actions.input import parse_hotkey
from assistant.actions.registry import ActionError
from assistant.actions.screen import Element

# После перехода старая нумерация элементов больше не годится.
NAVIGATION_TOOLS = {
    "open_app",
    "open_url",
    "focus_window",
    "close_app",
    "open_folder",
    "web_search",
    "youtube_search",
    "window_action",
}

# Проверяем также реальную подпись в окне. Поле risky, которое заполняет модель,
# может только добавить вопрос, но не убрать его.
_RISK = re.compile(
    r"(?<![а-яa-z])(?:отправ|отошл|отосла|вышли\b|выслать|пошли\b|разосл|разошл|пересла|перешл|"
    r"удал|стереть|сотри|очист|уничтож|в корзину|перезапис|заменить файл|отформатир|"
    r"выключ|завершить работу|оплат|плат[ёе]ж|заплат|купить|купи\b|покупк|перевести деньги|"
    r"перевод (?:средств|денег)|перевести (?:(?:на |по )?(?:карт|сч[ёе]т|номер)|\d)|"
    r"подписать|подписаться|опублик|публиков|оформить заказ|подтверд|разместить заказ|заказать|"
    r"без сохранения|не сохранять|поделиться|предоставить доступ|отменить подписку|"
    r"send(?:s|ing)?\b|resend|forward message|submit|publish|post(?:s|ing)?\b|shar(?:e|ing)\b|"
    r"delet(?:e|ing)|remov(?:e|ing)|eras(?:e|ing)|discard|trash|empty (?:recycle )?bin|overwrite|"
    r"pay(?:s|ing)?\b|payment|order now|place order|confirm|purchas(?:e|ing)|buy(?:s|ing)?\b|"
    r"checkout|check out|transfer|don.t save|do not save|subscribe\b|sign (?:and|document)|"
    r"remove-item|clear-content|del\b|rm\b|unlink|shutdown|stop-computer)",
    re.IGNORECASE,
)
# Навигация, выделение, поиск, копирование и отмена. Вставка из буфера может
# отправить строки прямо в терминал. У неизвестных сочетаний смысл зависит от программы.
_NAVIGATION = {0x09, 0x1B, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28}
_EDIT = {ord(c) for c in "ACFYZ"}


def risky_key(keys: str) -> bool:
    try:
        values = parse_hotkey(keys)
    except ActionError:
        return True
    modifiers, key = set(values[:-1]), values[-1]
    if key in _NAVIGATION and modifiers <= {0x10, 0x11}:
        return False
    if key in _EDIT and modifiers == {0x11}:
        return False
    return bool(modifiers) or not (48 <= key <= 57 or 65 <= key <= 90)


def sensitive(action: str, args: dict[str, Any], label: str = "") -> bool:
    if action == "hotkey" and risky_key(str(args.get("keys", ""))):
        return True
    if action == "type_text" and any(c in str(args.get("text", "")) for c in "\n\r\t"):
        return True
    if action == "close_app" and args.get("force"):
        return True
    if action in ("restart", "shutdown", "delete_file", "send_message", "mouse_click", "click_screen"):
        return True
    if action in ("run_shell", "click_ui_element", "open_url"):
        label += " " + " ".join(str(a) for a in args.values())
    return risky_label(label)


def _labels(label: str) -> tuple[str, str]:
    # Учитываем мнемоники Windows («От&править»), имена UIA (btnSendMessage)
    # и неразрывные пробелы в подписях. Исходная строка остаётся в вопросе.
    label = unicodedata.normalize("NFKC", label).replace("&", "")
    label = "".join(c for c in label if unicodedata.category(c) != "Cf")
    words = re.sub(r"(?<=[a-zа-яё])(?=[A-ZА-ЯЁ])", " ", label.replace("_", " "))
    return label, " ".join(words.split())


def risky_label(label: str) -> bool:
    return any(_RISK.search(text) for text in _labels(label))


# Не путать системную кнопку «Выключить» с «Выключить звук», перезапуском
# приложения или обновлением вкладки. Проверяем и имена UI Automation.
_PC = r"(?:пк|компьютер\w*|систем\w*|устройств\w*|windows|computer|pc|system|device)"
_END = (
    rf"(?:\s+{_PC}\b|\s+(?:button|menu item)\b"
    r"""|(?:\s+(?:сейчас|немедленно|now|anyway))?\s*[.!?…»”'")]*$)"""
)
_REBOOT = re.compile(r"\b(?:перезагруз\w*|перезапуст\w*|перезапуск|restart|reboot)" + _END, re.IGNORECASE)
_POWER_OFF = re.compile(
    r"\b(?:выключ\w*|отключить питание|заверш(?:ить работу|ение работы)|shut\s*down|power\s*off)" + _END,
    re.IGNORECASE,
)


def power_question(*labels: str) -> str:
    """Распознанная кнопка питания требует ответа при любом уровне доступа Live."""
    for label in labels:
        for text in _labels(label):
            if _REBOOT.search(text):
                return "Перезагрузить компьютер?"
            if _POWER_OFF.search(text):
                return "Выключить компьютер?"
    return ""


def _risky_ui_text(text: str) -> bool:
    # Только очистка самого поля. «Очистить историю поиска» остаётся удалением.
    text = re.sub(
        r'\bочистить (?:поиск|(?:строку|поле) поиска)\s*[»”"]?[.!]?\s*$',
        "",
        text,
        flags=re.IGNORECASE,
    )
    return risky_label(text)


def risky_target(element: Element) -> bool:
    """Название поля («Отправить сообщение») описывает его назначение. Клик ставит туда курсор."""
    return element.kind != "Edit" and (
        _risky_ui_text(element.name)
        or risky_label(element.automation_id)
        or bool(power_question(element.name, element.automation_id))
    )


def risky_click_title(title: str) -> bool:
    """Указание дальнейшей цели при выборе чата не делает этот шаг отправкой."""
    # Не отбрасываем «для отправки» у кнопки или значка отправки.
    title = re.sub(
        r"\b((?:чат|диалог|контакт|поле ввода|строку поиска|переписку)\b(?:\s+(?:с\s+[\w.-]+|«[^»]+»))?)"
        r",?\s+(?:для отправки|перед отправкой|чтобы отправить)\b",
        r"\1 ",
        title,
        flags=re.IGNORECASE,
    )
    return _risky_ui_text(title)


def step_title(name: str, description: str, args: dict[str, Any]) -> str:
    """Не выносим команды оболочки, секреты и длинные диктовки на панель."""
    if name == "volume_set" and "percent" in args:
        return f"Установить громкость на {args['percent']} %"
    if name == "volume_change" and "delta" in args:
        return f"{'Увеличить' if args['delta'] > 0 else 'Уменьшить'} громкость на {abs(args['delta'])} %"
    if name == "click_ui_element" and args.get("text"):
        return f"Нажать «{args['text']}»"
    if name == "hotkey" and args.get("keys"):
        return f"Нажать {args['keys']}"
    if name == "wait" and "seconds" in args:
        return f"Подождать {args['seconds']:g} с"
    if name == "open_app" and args.get("name"):
        return f"Открыть «{args['name']}»"
    values = [
        str(v)
        for key, v in args.items()
        if key in {"name", "title", "keys", "percent", "amount", "path", "direction", "seconds"} and v != ""
    ]
    title = description.partition(" (")[0]
    return (title + (" — " + ", ".join(values) if values else ""))[:180]
