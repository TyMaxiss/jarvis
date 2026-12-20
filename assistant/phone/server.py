"""Локальный TLS-канал. В сеть не публикуются API окон, текстовые команды или имена действий."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import ssl
import struct
import threading
from collections.abc import Callable
from typing import Any, Protocol

from assistant.audio.capture import BLOCK_SIZE
from assistant.phone.access import PORT, Access, Interface, interfaces, pairing_image

log = logging.getLogger(__name__)

# uint32 длина, затем JSON в UTF-8 или 0x01 + uint32 номер сеанса + 32 мс PCM16LE.
MAX_CONTROL = 4096
MAX_REPLY = 65536
AUDIO_LENGTH = 5 + BLOCK_SIZE * 2
Send = Callable[[dict[str, Any]], None]


class Session(Protocol):
    @property
    def active(self) -> bool: ...
    @property
    def screen_mode(self) -> str: ...
    def control(self, message: dict[str, Any]) -> None: ...
    def audio(self, turn: int, pcm: bytes) -> None: ...
    def refresh_screen(self) -> None: ...
    def interrupt(self) -> None: ...
    def close(self) -> None: ...


def encode(message: dict[str, Any]) -> bytes:
    data = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode()
    if not 1 <= len(data) <= MAX_REPLY:
        raise ValueError("Слишком длинное сообщение")
    return struct.pack("!I", len(data)) + data


async def receive(reader: asyncio.StreamReader) -> dict[str, Any] | bytes:
    size = struct.unpack("!I", await reader.readexactly(4))[0]
    if not 1 <= size <= MAX_CONTROL:
        raise ValueError("Неверная длина")
    data = await reader.readexactly(size)
    if data[0] == 1 and len(data) == AUDIO_LENGTH:
        return data
    if data[0] == ord("{"):
        message = json.loads(data.decode("utf-8"))
        if isinstance(message, dict) and isinstance(message.get("type"), str):
            return message
    raise ValueError("Неверное сообщение")


class PhoneServer:
    """Привязан к выбранному локальному интерфейсу, разрешён ровно один клиент."""

    def __init__(self, access: Access, make_session: Callable[[Send], Session], *, port: int = PORT) -> None:
        self.access = access
        self._factory = make_session
        self._port = port
        self._lock = threading.RLock()
        self._interface: Interface | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._session: Session | None = None
        self._writers: set[asyncio.StreamWriter] = set()  # только из потока asyncio
        self._connected = ""
        self._failure = ""

    @property
    def enabled(self) -> bool:
        return bool(self._interface and not self._stop.is_set())

    def status(self) -> dict[str, Any]:
        with self._lock:
            iface = self._interface
            session = self._session
            return {
                "enabled": self.enabled,
                "addresses": [{"name": i.name, "address": i.address} for i in interfaces()],
                "address": iface.address if iface else "",
                "port": self._port,
                "paired": self.access.paired,
                "connected": self._connected,
                "active": bool(session and session.active),
                "seconds": self.access.seconds_left,
                "error": self._failure,
            }

    def enable(self, address: str) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise ValueError("Сначала отключите доступ с телефона")
            iface = next((i for i in interfaces() if i.address == address), None)
            if iface is None:
                raise ValueError("Выберите локальный адрес компьютера")
            context = self.access.context()
            self._failure = ""
            self._stop.clear()
            ready = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(iface, context, ready), name="phone-tls", daemon=True
            )
            self._thread.start()
            if not ready.wait(5):
                self._stop.set()
                raise ValueError("Сервер не запустился вовремя")
            if self._failure:
                raise ValueError(self._failure)

    def issue_qr(self) -> str:
        with self._lock:
            if not self._interface or self._stop.is_set():
                raise ValueError("Сначала включите подключение")
            if self._connected:
                raise ValueError("Сначала отключите текущий телефон")
            return pairing_image(self.access.issue(self._interface.address, self._port))

    def refresh_screen(self) -> None:
        session = self._session
        if session is not None:
            session.refresh_screen()

    def interrupt(self) -> None:
        session = self._session
        if session is not None:
            session.interrupt()

    def disable(self, *, forget: bool = False) -> None:
        with self._lock:
            self._stop.set()
            self.access.cancel()
            self.interrupt()
            if self._thread is not None:
                self._thread.join(timeout=2)
            if forget:
                self.access.forget()
            self._failure = ""

    def _run(self, iface: Interface, context: ssl.SSLContext, ready: threading.Event) -> None:
        try:
            asyncio.run(self._serve(iface, context, ready))
        except OSError:
            self._failure = f"Не удалось открыть {iface.address}:{self._port}. Проверьте адрес и порт."
            log.warning("Не удалось открыть локальный порт телефона", exc_info=True)
        except Exception:
            self._failure = "Сервер телефона остановлен из-за ошибки"
            log.exception("Ошибка локального сервера")
        finally:
            self._interface = None
            self.access.cancel()
            self._stop.set()
            ready.set()

    async def _serve(self, iface: Interface, context: ssl.SSLContext, ready: threading.Event) -> None:
        server = await asyncio.start_server(
            self._accept,
            iface.address,
            self._port,
            family=socket.AF_INET,
            ssl=context,
            ssl_handshake_timeout=4,
            ssl_shutdown_timeout=1,
            limit=MAX_CONTROL * 2,
            backlog=6,
        )
        try:
            self._port = server.sockets[0].getsockname()[1]
            self._interface = iface
            ready.set()
            check_at = asyncio.get_running_loop().time() + 3
            while not self._stop.is_set():
                await asyncio.sleep(0.1)
                now = asyncio.get_running_loop().time()
                if now >= check_at:
                    check_at = now + 3
                    if iface not in interfaces():
                        self._failure = "Локальный адрес изменился. Включите доступ заново."
                        self._stop.set()
                        self.interrupt()
        finally:
            # В Python 3.12 выход из «async with server» ждёт клиентов, даже если
            # они молчат. При отключении доступа разрываем и неавторизованные соединения.
            server.close()
            for writer in tuple(self._writers):
                writer.transport.abort()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(server.wait_closed(), timeout=0.8)

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        loop = asyncio.get_running_loop()
        session: Session | None = None
        address = writer.get_extra_info("peername")[0]
        self._writers.add(writer)
        iface = self._interface

        def write(message: dict[str, Any]) -> None:
            if writer.is_closing() or self._stop.is_set():
                return
            try:
                if writer.transport.get_write_buffer_size() > MAX_REPLY * 4:
                    raise ValueError("Телефон не читает ответы")
                writer.write(encode(message))
            except (ValueError, OSError):
                writer.close()

        def send(message: dict[str, Any]) -> None:
            # Ответы приходят и из рабочих потоков распознавания, задач и озвучки.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(write, message)

        try:
            if self._stop.is_set() or not iface or not iface.accepts(address):
                return
            auth = await asyncio.wait_for(receive(reader), timeout=5)
            if not isinstance(auth, dict) or self._stop.is_set() or iface not in interfaces():
                return
            if self._session is not None:
                write({"type": "busy"})
                return
            token = self.access.authenticate(auth["type"], auth.get("secret", ""))
            if token is None:
                write({"type": "denied"})
                return
            self.access.cancel()
            session = self._factory(send)
            self._session, self._connected = session, address
            write(
                {
                    "type": "ready",
                    "computer": socket.gethostname()[:64],
                    "token": token,
                    "screen_mode": session.screen_mode,
                    "live_controls": True,
                }
            )
            while not self._stop.is_set():
                msg = await asyncio.wait_for(receive(reader), timeout=12)
                if self._stop.is_set():
                    break
                if isinstance(msg, bytes):
                    session.audio(struct.unpack_from("!I", msg, 1)[0], msg[5:])
                elif msg["type"] == "ping":
                    write({"type": "pong", "screen_mode": session.screen_mode})
                else:
                    session.control(msg)
        except (OSError, EOFError, ValueError, RecursionError, asyncio.IncompleteReadError):
            # Не записываем в лог содержимое сетевых сообщений и секреты.
            pass
        except Exception:
            log.exception("Ошибка сеанса телефона")
        finally:
            self._writers.discard(writer)
            if session is not None:
                session.interrupt()
                self._session, self._connected = None, ""
                session.close()
            writer.close()
