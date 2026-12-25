"""Кадр Live живёт только до следующего планирования. Номера относятся к этому кадру."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from assistant.actions import winapi
from assistant.actions.registry import ActionError
from assistant.actions.screen import (
    INTERACTIVE,
    MAX_ELEMENTS,
    Desktop,
    Element,
    Screen,
    Shot,
    WindowsDesktop,
    _jpeg,
    clean_name,
    worth_listing,
)
from assistant.live.plan import Step

if TYPE_CHECKING:
    from PIL import Image

_POINT_TARGETS = INTERACTIVE | {"Text", "Image", "Custom"}
_CHANGED = "Окно изменилось. Нужен свежий экран."
_MISSING = "Элемент исчез, изменился или неоднозначен. Нужен свежий список."


def _label(element: Element) -> str:
    return "Поле пароля" if element.password else clean_name(element.name) or f"Без имени ({element.kind})"


_WINDOW_BUTTONS = {
    "закрыть", "свернуть", "развернуть", "восстановить", "close", "minimize", "maximize", "restore",
}


def _informative(element: Element) -> bool:
    """Рамка окна и подпись холста не описывают то, что нарисовано внутри."""
    if element.password:
        return False
    if element.kind == "Button" and element.name.casefold() in _WINDOW_BUTTONS:
        return False
    if element.kind in INTERACTIVE:
        return bool(element.name.strip()) or element.kind == "Edit" or element.focused
    return element.kind == "Text" and bool(element.name.strip())


def _visible(elements: list[Element]) -> list[Element]:
    """Внутри кнопки WPF тот же текст иногда имеет свой номер. Оставляем номер кнопки."""
    buttons: dict[str, list[Element]] = {}
    for item in elements:
        if item.kind in INTERACTIVE and item.name and not item.password and not item.rect.empty:
            buttons.setdefault(item.name, []).append(item)
    visible = []
    for item in elements:
        if not (worth_listing(item) or item.focused):
            continue
        if item.kind == "Text" and not item.focused and not item.password:
            box = item.rect
            if any(
                parent.rect.left <= box.left and parent.rect.top <= box.top
                and parent.rect.right >= box.right and parent.rect.bottom >= box.bottom
                for parent in buttons.get(item.name, ())
            ):
                continue
        visible.append(item)
    return visible


def _identity(window: winapi.WindowInfo) -> tuple[int, int, str]:
    return window.hwnd, window.pid, window.class_name


def _recheck_window(desktop: Desktop, expected: winapi.WindowInfo) -> winapi.WindowInfo:
    # Окно уже выбрано. Для того же HWND достаточно свежих сведений Win32, без
    # повторного обхода процессов Джарвиса и его родителей на каждом шаге.
    if (
        isinstance(desktop, WindowsDesktop) and expected.hwnd
        and winapi.api().GetForegroundWindow() == expected.hwnd
    ):
        return winapi.window_info(expected.hwnd)
    return desktop.target_window()


def _read(desktop: Desktop, hwnd: int, *, require_complete: bool = False) -> list[Element]:
    if not hwnd:
        return []
    if isinstance(desktop, WindowsDesktop):
        return desktop.live_elements(hwnd, require_complete=require_complete)
    return desktop.visible_elements(hwnd)


def _line(element: Element) -> str:
    status = " ".join(
        word
        for word in (
            element.state,
            "фокус" if element.focused else "",
            "" if element.enabled else "недоступно",
        )
        if word
    )
    return f"{element.kind} «{_label(element)}»" + (f" {status}" if status else "")


@dataclass(frozen=True)
class Tree:
    window: winapi.WindowInfo
    elements: list[Element]

    def controls_at(self, point: tuple[int, int]) -> tuple[Element, ...]:
        """Все цели под точкой, включая кнопку под значком и элементы за пределами списка модели."""
        x, y = point
        return tuple(
            e
            for e in self.elements
            if (e.kind in _POINT_TARGETS or e.password)
            and e.rect.left <= x < e.rect.right
            and e.rect.top <= y < e.rect.bottom
        )

    def count(self, text: str) -> int:
        """Проверяем содержимое окна, а не инструкцию модели, номера, роли или координаты."""
        needle = " ".join(text.casefold().split())
        values = [self.window.title]
        values.extend(
            f"{element.name} {element.state}"
            for element in self.elements
            if not element.password and not element.rect.empty
        )
        return sum(needle in " ".join(value.casefold().split()) for value in values)

    def changes(self, before: Tree) -> bool:
        return self.window != before.window or self.elements != before.elements

    def controls_named(self, label: str) -> list[Element]:
        return [
            e for e in self.elements
            if e.kind in INTERACTIVE and not e.rect.empty and e.name.strip() == label.strip()
        ]

    def unique_control(self, label: str) -> Element:
        """Новая цель по проверенной подписи, без похожих слов и догадок о доступности."""
        name = label.strip()
        controls = self.controls_named(name)
        if (
            len(controls) != 1 or not controls[0].enabled or controls[0].password
            or name.endswith(("…", "..."))
        ):
            raise ActionError(_MISSING)
        return controls[0]


@dataclass(frozen=True)
class CheckedTree:
    """Результат проверки для следующего шага. Для ввода всегда заново находим саму цель."""

    tree: Tree
    revision: int
    at: float = field(default_factory=time.monotonic)

    def fresh(self, revision: int) -> Tree | None:
        if self.revision == revision and time.monotonic() - self.at < 0.1:
            return self.tree
        return None


@dataclass(frozen=True)
class Frame:
    desktop: Desktop
    seen: Tree
    visible: list[Element]
    shot: Shot | None
    image: Image.Image | None
    jpeg: bytes | None
    omitted: int = 0
    controls_ok: bool = True

    @classmethod
    def read(
        cls, screen: Screen, vision: bool, *, prefer_tree: bool = False, query: str = "",
        image_requested: bool = False, text_fallback: bool = False, checked: Tree | None = None,
        require_complete: bool = False,
    ) -> Frame:
        desktop = screen.desktop
        window = desktop.target_window()
        controls_ok = True
        try:
            elements = (
                checked.elements if checked and checked.window == window and not require_complete
                else _read(desktop, window.hwnd, require_complete=require_complete)
            )
        except (ActionError, OSError):
            if not (vision and text_fallback and prefer_tree):
                raise
            # Можно объяснить картинку. До успешного чтения UIA ввод запрещён.
            elements = []
            controls_ok = False
        visible = _visible(elements)
        need_image = vision and (image_requested or not prefer_tree or not any(map(_informative, visible)))
        if query:
            needle = query.casefold()
            visible = [e for e in visible if not e.password and needle in _label(e).casefold()]
        omitted = max(0, len(visible) - MAX_ELEMENTS)
        if omitted:
            # Сохраняем фокус и кнопки в длинных окнах. Номера принадлежат именно этому списку.
            visible.sort(key=lambda e: (not e.focused, e.kind not in INTERACTIVE))
            visible = visible[:MAX_ELEMENTS]
        shot = image = jpeg = None
        if need_image:
            try:
                monitor, image = desktop.screenshot(window.hwnd)
                shot, jpeg = _jpeg(monitor, image)
            except (ActionError, OSError):
                # Снимок не получен даже при повторе. Номера элементов ещё
                # пригодны, а клик по старым координатам останется недоступным.
                if not text_fallback or not elements:
                    raise
                image = None
        current = _recheck_window(desktop, window)
        if _identity(current) != _identity(window) or current.title != window.title:
            raise ActionError(_CHANGED)
        return cls(desktop, Tree(window, elements), visible, shot, image, jpeg, omitted, controls_ok)

    @property
    def window(self) -> winapi.WindowInfo:
        return self.seen.window

    @property
    def available(self) -> bool:
        return bool(self.window.hwnd and self.window.pid and self.window.process)

    def report(self) -> str:
        caption = (
            f"Окно «{clean_name(self.window.title)}», app={self.window.process}"
            if self.available
            else ("Активная программа не определена. Откройте или выберите окно.")
        )
        if self.shot:
            caption += f". Снимок монитора {self.shot.width}×{self.shot.height}."
        if not self.controls_ok:
            caption += " Не удалось проверить элементы. Для управления повтори refresh_screen."
        elif self.omitted:
            caption += f" Ещё {self.omitted} элементов. Ищи по подписи через refresh_screen(query=...)."
        elif not self.visible:
            caption += " Подходящих элементов нет."
        lines = [caption]
        for i, element in enumerate(self.visible, 1):
            line = f"{i}. {_line(element)}"
            if self.shot:
                x, y = element.rect.center
                area = self.shot.monitor
                if area.left <= x < area.right and area.top <= y < area.bottom:
                    line += f" {self.shot.to_shot(x, y)}"
            lines.append(line)
        return "\n".join(lines)

    def window_changed(self) -> bool:
        """Быстрая сверка после ожидания модели, без чтения элементов и снимка."""
        try:
            return _identity(_recheck_window(self.desktop, self.window)) != _identity(self.window)
        except (ActionError, OSError):
            return True

    def current_window(self) -> winapi.WindowInfo:
        """Проверка привязки шага без обхода дерева."""
        current = _recheck_window(self.desktop, self.window)
        if not self.available or _identity(current) != _identity(self.window):
            raise ActionError(_CHANGED)
        return current

    def current(self, elements: list[Element] | None = None) -> Tree:
        """Только локальный обход. Смена окна запрещает продолжать старый план."""
        current = self.current_window()
        if elements is None:
            elements = _read(self.desktop, current.hwnd, require_complete=True)
            if _identity(_recheck_window(self.desktop, current)) != _identity(current):
                raise ActionError(_CHANGED)
        return Tree(current, elements)

    def focus(self) -> None:
        """Возврат из панели самого Джарвиса допустим, переключение из другой программы — нет."""
        if not isinstance(self.desktop, WindowsDesktop):
            return
        user = winapi.api()
        hwnd = user.GetForegroundWindow()
        if (
            hwnd and hwnd != self.window.hwnd and winapi.window_pid(hwnd) in winapi.own_process_tree()
            and _identity(self.desktop.target_window()) == _identity(self.window)
        ):
            winapi.activate_window(self.window.hwnd)
        self.guard()

    def guard(self) -> None:
        """Быстрая проверка прямо перед отправкой ввода, в том числе из потока COM."""
        if isinstance(self.desktop, WindowsDesktop):
            user = winapi.api()
            hwnd = self.window.hwnd
            if (
                user.GetForegroundWindow() != hwnd
                or winapi.window_pid(hwnd) != self.window.pid
                or not user.IsWindowEnabled(hwnd)
                or user.IsIconic(hwnd)
            ):
                raise ActionError(_CHANGED)
        elif _identity(self.desktop.target_window()) != _identity(self.window):
            raise ActionError(_CHANGED)

    def target(self, step: Step) -> Element | None:
        if step.element is not None:
            if step.element > len(self.visible):
                raise ActionError("Такого номера нет в списке")
            element = self.visible[step.element - 1]
            if _label(element) != step.label.strip() or not element.enabled or element.rect.empty:
                raise ActionError("Номер, подпись или доступность элемента не совпадают")
            if element.password:
                raise ActionError("Поле пароля заполняет только пользователь")
            return element
        if step.at is not None:
            x, y = step.at
            if not self.shot or x >= self.shot.width or y >= self.shot.height:
                raise ActionError("Координаты вне снимка или снимка нет")
        return None

    def point(self, step: Step, target: Element | None) -> tuple[int, int]:
        if target:
            return target.rect.center
        if not self.shot or step.at is None:
            raise ActionError("Нет точки на снимке")
        return self.shot.to_screen(*step.at)

    def region(self, step: Step, *, original: bool = False) -> Image.Image:
        if not self.shot or self.image is None:
            raise ActionError("Нет снимка для проверки точки")
        image = self.image
        if not original:
            monitor, image = self.desktop.screenshot(self.window.hwnd)
            if monitor != self.shot.monitor or image.size != self.image.size:
                raise ActionError("Монитор или масштаб изменился")
        x, y = self.point(step, None)
        x, y = x - self.shot.monitor.left, y - self.shot.monitor.top
        return image.crop((x - 30, y - 20, x + 30, y + 20)).convert("RGB")


def changed_region(a: Image.Image, b: Image.Image) -> bool:
    from PIL import ImageChops

    # Игнорируем мигание отдельных пикселей и шум рендеринга шрифта.
    counts = ImageChops.difference(a, b).convert("L").histogram()
    return sum(counts[20:]) >= 0.025 * a.width * a.height


def locate(elements: list[Element], original: Element) -> Element:
    """Номер может сместиться. Ищем тот же элемент, без нечёткого поиска или слепого щелчка."""
    matches = [
        e
        for e in elements
        if e.kind == original.kind
        and e.name == original.name
        and e.automation_id == original.automation_id
        and (not original.native_hwnd or original.native_hwnd == e.native_hwnd)
        and e.enabled
        and not e.password
        and e.state == original.state
        and not e.rect.empty
    ]
    if len(matches) == 1 and original.automation_id:
        return matches[0]
    anchored = [e for e in matches if e.rect == original.rect]
    if len(anchored) != 1:
        raise ActionError(_MISSING)
    return anchored[0]
