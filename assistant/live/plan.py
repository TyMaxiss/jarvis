"""Структурированный план одной программы. Проверяется целиком до первого ввода."""

from __future__ import annotations

import math
import unicodedata
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from assistant.actions.input import parse_hotkey
from assistant.actions.registry import ActionError

MAX_STEPS = 12
Point = Annotated[list[Annotated[int, Field(ge=0, le=32767)]], Field(min_length=2, max_length=2)]
Kind = Literal["click", "double_click", "type", "key", "scroll", "wait"]
CONTROL_TOOLS = ("click_ui_element", "click_screen", "mouse_click", "hotkey", "type_text", "scroll")


class _Object(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Expect(_Object):
    kind: Literal["tree_text", "screen_change", "region_change", "none"]
    text: str = Field("", max_length=200)

    @model_validator(mode="after")
    def check(self) -> Expect:
        if (self.kind == "tree_text") != bool(self.text.strip()):
            raise ValueError("Для tree_text нужен текст нового результата")
        return self


class Step(_Object):
    kind: Kind
    title: str = Field(min_length=1, max_length=160, description="Короткая подпись шага для пользователя")
    expect: Expect
    element: int | None = Field(None, ge=1, le=150)
    label: str = Field("", max_length=200, description="Точное имя из окна или только что проверенный текст")
    at: Point | None = Field(None, description="Пиксели снимка [x, y], если элемента нет в списке")
    text: str = Field("", max_length=200, description="Строка для type или сочетание для key")
    direction: Literal["up", "down", "left", "right"] | None = None
    pages: float = Field(1, gt=0, le=10)
    seconds: float = Field(0, ge=0, le=10)
    risky: bool = Field(False, description="Отправка, удаление, платёж или другое необратимое действие")

    @property
    def follows_text(self) -> bool:
        return self.kind == "click" and not self.at and self.element is None and bool(self.label.strip())

    @model_validator(mode="after")
    def check(self) -> Step:
        if not self.title.strip():
            raise ValueError("Назовите действие")
        if self.at is not None and self.element is not None:
            raise ValueError("Выберите либо элемент, либо точку снимка")
        if not self.follows_text and (self.element is not None) != bool(self.label.strip()):
            raise ValueError("Номер элемента и подпись указываются вместе")
        if (
            self.kind in ("click", "double_click", "scroll") and self.at is None
            and self.element is None and not self.follows_text
        ):
            raise ValueError("Нужна цель в текущем окне")
        if self.kind in ("type", "key"):
            if not self.text or self.at is not None:
                raise ValueError("Для ввода нужна строка или клавиша")
            if self.kind == "key":
                try:
                    codes = parse_hotkey(self.text)
                except ActionError as exc:
                    raise ValueError("Неизвестная клавиша") from exc
                if len(codes) > 5 or any(key in (0x5B, 0x5C) for key in codes):
                    raise ValueError("Для работы с другой программой откройте её отдельным действием")
            elif (
                any(unicodedata.category(c) in ("Cc", "Cs") for c in self.text)
                or len(self.text.encode("utf-16-le")) > 400
            ):
                raise ValueError("Введите одну строку до 200 символов без перевода строки и табуляции")
        elif self.text:
            raise ValueError("Текст нужен только для ввода или клавиши")
        if self.kind == "wait":
            if self.at or self.element or not self.seconds or not math.isfinite(self.seconds):
                raise ValueError("Укажите задержку от 0 до 10 секунд без цели")
        elif self.seconds:
            raise ValueError("Задержка доступна только в wait")
        if (self.kind == "scroll") != (self.direction is not None):
            raise ValueError("Укажите направление прокрутки")
        if self.expect.kind == "region_change" and self.at is None:
            raise ValueError("Проверка области доступна только для точки на снимке")
        return self


class Plan(_Object):
    app: str = Field(min_length=1, max_length=260, description="Программа из поля app последнего экрана")
    steps: list[Step] = Field(min_length=1, max_length=MAX_STEPS)
    done: bool = False
    summary: str = Field("", max_length=300)

    @model_validator(mode="after")
    def check(self) -> Plan:
        for i, step in enumerate(self.steps):
            if not step.follows_text:
                continue
            previous = self.steps[i - 1].expect if i else None
            if not previous or previous.kind != "tree_text" or previous.text.strip() != step.label.strip():
                raise ValueError("Клик без номера допустим только сразу после tree_text с той же подписью")
        if self.done and (not self.summary.strip() or self.steps[-1].expect.kind != "tree_text"):
            raise ValueError("Для завершения нужен проверяемый текст последнего шага и короткий итог")
        return self


def plan_tool(*, points: bool = True) -> dict[str, Any]:
    """Схема без ссылок на вложенные типы для разных OpenAI-совместимых API."""
    schema = Plan.model_json_schema()
    definitions = schema.pop("$defs")
    if not points:
        del definitions["Step"]["properties"]["at"]
        definitions["Expect"]["properties"]["kind"]["enum"].remove("region_change")

    def inline(node: Any) -> Any:
        if isinstance(node, list):
            return [inline(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return inline(definitions[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            return inline({**node["anyOf"][0], **{k: v for k, v in node.items() if k != "anyOf"}})
        return {
            key: (
                {prop: inline(value) for prop, value in item.items()} if key == "properties" else inline(item)
            )
            for key, item in node.items()
            if key not in ("title", "default")
        }

    return {
        "type": "function",
        "function": {
            "name": "run_plan",
            "description": (
                "Все предсказуемые действия в одном окне за один вызов (до 12 шагов). "
                "При несовпадении план остановится."
            ),
            "parameters": inline(schema),
        },
    }


PROMPT = """
Для управления окном вызови один run_plan со ВСЕМИ предсказуемыми шагами по порядку, включая
нажатия, набор и клавиши. Например, три известные кнопки в одном окне — три шага в steps.
У промежуточных нажатий без ожидаемого изменения укажи expect={"kind":"none"}. Джарвис сам
перепроверит следующую цель. Не дели серию на отдельные вызовы и не вставляй паузы между ними.
Бери app, номер element и точную подпись label из свежего списка. Для кнопок
без подписи используй at=[x,y] только при наличии снимка в текущем запросе. Не придумывай номера.
Если после шага в том же окне появится известная кнопка или результат поиска, включи его в тот же план.
Например, у ввода запроса укажи expect={"kind":"tree_text","text":"Маша"}, затем click с label="Маша"
без element. Так можно только сразу после совпадающего tree_text. При неоднозначности шаг остановится.
tree_text сам ждёт появления цели до 1,5 с. Не вставляй перед проверкой отдельный wait.
Не запрашивай повторно данные из списка. Для поиска в сокращённом списке используй
refresh_screen(query="часть имени").
Для type и key место задаёт element или уже проверенный фокус. Для scroll укажи цель и направление.
Если открылось другое окно или результат непредсказуем, изучи экран в ответе инструмента и продолжай
исходную задачу до результата. Старые номера и координаты больше не действуют. Для смены приложения
используй open_app или focus_window отдельно. Не управляй интерфейсом через команды оболочки.
Не останавливайся на описании окна, когда просят выполнить действие. Сначала проверь, что уже сделано.
Если нужное окно ещё не готово, вызови refresh_screen с коротким ожиданием. Не повторяй сделанное.
Для поиска в приложении используй его интерфейс. Не отправляй запрос в веб-поиск без просьбы об этом.
Для каждого шага укажи title по-русски и expect.kind. tree_text с text проверяет ПОЯВЛЕНИЕ текста.
screen_change проверяет изменение элементов, region_change — области у точки. Указывай их только
если изменение действительно ожидается. Для флажка укажи tree_text с точным именем и новым
состоянием, например «Сетка вкл». Для шага без проверки результата используй none.
В title описывай только текущее действие. Для нажатия укажи название кнопки или значка.
Ставь risky=true на том шаге, который отправляет сообщение, удаляет данные, оплачивает заказ
или имеет другие серьёзные последствия. Открытие чата, поиск и набор черновика — обычные шаги.
Джарвис сам проверит права и при необходимости запросит подтверждение. После отказа прекрати
задачу. Не повторяй сделанное при ошибке проверки. Если финальный tree_text доказывает успех,
укажи done=true и краткий итог summary. Не сообщай об успехе заранее. Если данных не хватает, спроси.
"""
