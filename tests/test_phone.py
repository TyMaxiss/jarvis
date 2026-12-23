"""Соединение с телефоном по настоящему TLS, без открытия порта для соседних компьютеров."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import socket
import ssl
import struct
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant.actions import closing
from assistant.config import AppConfig
from assistant.live.access import LiveAccess
from assistant.phone import access, server
from assistant.phone.access import Access, Interface
from assistant.phone.server import PhoneServer, encode
from assistant.phone.session import PhoneConfirmation, PhoneSession
from assistant.pipeline import Pipeline
from assistant.tts.base import RoutedSpeaker
from tests.closing_fakes import FakeApps
from tests.conftest import wait_until
from tests.test_pipeline import build
from tests.voice_fakes import FakeSTT, FakeVAD, blocks, silence, speech


def test_private_subnet_only(monkeypatch: pytest.MonkeyPatch) -> None:
    iface = Interface("LAN", "192.168.3.15", ipaddress.IPv4Network("192.168.3.0/24"))
    assert iface.accepts("192.168.3.32")
    for bad in ["127.0.0.1", "192.168.3.15", "192.168.3.255", "192.168.4.1", "2001:db8::1", "8.8.8.8"]:
        assert not iface.accepts(bad)
    addresses = ["0.0.0.0", "127.0.0.1", "192.168.3.15", "203.0.113.1", "169.254.1.1", "172.32.0.13"]
    adapters = {
        str(i): [SimpleNamespace(family=socket.AF_INET, address=ip, netmask="255.255.255.0")]
        for i, ip in enumerate(addresses)
    }
    monkeypatch.setattr(access.psutil, "net_if_addrs", lambda: adapters)
    monkeypatch.setattr(
        access.psutil, "net_if_stats", lambda: {k: SimpleNamespace(isup=True) for k in adapters}
    )
    assert [item.address for item in access.interfaces()] == ["192.168.3.15"]


def test_qr_is_one_use_expires_and_replaces_previous_phone(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Access()
    gate.context()
    clock = [100.0]
    monkeypatch.setattr(access, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    expired = gate.issue("192.168.2.2").split("|")[-1]
    clock[0] += 121
    assert gate.seconds_left == 0 and gate.authenticate("pair", expired) is None
    old = gate.issue("192.168.2.2").split("|")[-1]
    new = gate.issue("192.168.2.2").split("|")[-1]
    assert gate.authenticate("pair", old) is None
    token = gate.authenticate("pair", new)
    assert token and token != new and gate.authenticate("pair", new) is None
    assert gate.authenticate("auth", token) == ""
    assert gate.authenticate("auth", new) is None
    assert gate.authenticate("auth", "я" * 43) is None
    replacement = gate.issue("192.168.2.2").split("|")[-1]
    assert gate.authenticate("pair", replacement)
    assert gate.authenticate("auth", token) is None
    gate.forget()
    assert not gate.paired


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI есть только в Windows")
def test_windows_saved_pairing_uses_dpapi(tmp_path: Path) -> None:
    path = tmp_path / "phone.dat"
    gate = Access(path)
    gate.context()
    token = gate.authenticate("pair", gate.issue("192.168.3.2").split("|")[-1])
    assert token and path.is_file()
    assert token.encode() not in path.read_bytes() and b"PRIVATE KEY" not in path.read_bytes()
    restored = Access(path)
    restored.context()
    assert restored.fingerprint == gate.fingerprint and restored.authenticate("auth", token) == ""
    restored.forget()
    assert not path.exists()


class Client:
    def __init__(self, status: dict[str, Any], fingerprint: str) -> None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # как на телефоне, доверие только по отпечатку из QR
        raw = socket.create_connection((status["address"], status["port"]), timeout=4)
        self.sock = ctx.wrap_socket(raw)
        assert hashlib.sha256(self.sock.getpeercert(binary_form=True)).hexdigest() == fingerprint
        self.reader = self.sock.makefile("rb")
        self.items: list[dict[str, Any]] = []

    def send(self, kind: str, **fields: Any) -> None:
        self.sock.sendall(encode({"type": kind, "id": 1, **fields}))

    def until(self, kind: str) -> dict[str, Any]:
        for _ in range(24):
            header = self.reader.read(4)
            if not header:
                raise EOFError
            message = json.loads(self.reader.read(struct.unpack("!I", header)[0]))
            self.items.append(message)
            if message["type"] == kind:
                return message
        raise AssertionError(self.items)

    def say(self, value: int, turn: int = 1) -> None:
        self.audio(np.concatenate([speech(value, 736), silence(850)]), turn)

    def audio(self, samples: np.ndarray, turn: int = 1) -> None:
        for block in blocks(samples):
            self.sock.sendall(struct.pack("!IBI", 1029, 1, turn) + block.tobytes())

    def close(self) -> None:
        self.reader.close()
        self.sock.close()


@pytest.fixture
def lan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    windows = FakeApps(monkeypatch, count=2)
    pc, speaker, actions = build(tmp_path, close_all=closing.close_all_apps)
    local = SimpleNamespace(name="loop", address="127.0.0.1", accepts=lambda peer: peer == "127.0.0.1")
    monkeypatch.setattr(server, "interfaces", lambda: [local])
    stt = FakeSTT(
        {
            5211: "Громкость на сорок",
            5212: "Который час?",
            5213: "Стоп",
            5214: "Выключи компьютер",
            5215: "Включи режим диалога",
            5216: "Проверь часы",
            5217: "Закрой все программы",
        }
    )
    cfg = AppConfig()
    model = SimpleNamespace(agent=None, stt=stt)
    gate = Access()
    host = PhoneServer(
        gate,
        lambda send: PhoneSession(
            send, lambda: cfg, pc, RoutedSpeaker(speaker), lambda out: model.agent, model.stt, vad=FakeVAD()
        ),
        port=0,
    )
    assert not host.status()["enabled"]
    with pytest.raises(ValueError):
        host.enable("0.0.0.0")
    host.enable(local.address)
    clients = []

    def client() -> Client:
        entry = Client(host.status(), gate.fingerprint)
        clients.append(entry)
        return entry

    def paired() -> Client:
        secret = gate.issue(local.address).split("|")[-1]
        entry = client()
        entry.send("pair", secret=secret)
        assert entry.until("ready")["token"]
        return entry

    try:
        yield SimpleNamespace(
            windows=windows,
            host=host,
            client=client,
            paired=paired,
            config=cfg,
            gate=gate,
            actions=actions,
            desktop=speaker,
            stt=stt,
            pc=pc,
            model=model,
        )
    finally:
        for entry in clients:
            entry.close()
        host.disable()


def test_server_denies_random_peer_replay_and_second_connection(lan: SimpleNamespace) -> None:
    qr = lan.host.issue_qr()
    assert qr.startswith("data:image/png;base64,") and "qr" not in lan.host.status()
    wrong = lan.client()
    wrong.send("auth", secret="a" * 43)
    wrong.until("denied")
    current = lan.paired()
    token = current.items[0]["token"]
    assert token not in str(lan.host.status())
    second = lan.client()
    second.send("auth", secret=token)
    second.until("busy")
    current.close()
    assert wait_until(lambda: not lan.host.status()["connected"])
    reconnected = lan.client()
    reconnected.send("auth", secret=token)
    assert not reconnected.until("ready")["token"]
    lan.host.disable(forget=True)
    assert not lan.host.status()["enabled"] and not lan.gate.paired
    assert lan.gate.authenticate("auth", token) is None


def test_once_real_tls_command_no_echo_to_desktop(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="once")
    phone.until("listening")
    phone.say(5211, turn=8)  # чужая фраза
    phone.say(5212)
    assert phone.until("heard")["text"] == "Который час?"
    speech = phone.until("say")
    assert speech["text"] == "Сейчас 12:00"
    phone.send("played", utterance=speech["utterance"])
    assert phone.until("result")["ok"]
    phone.until("idle")
    phone.say(5211)
    phone.send("ping")
    phone.until("pong")
    assert lan.actions == ["time"] and not lan.desktop.said
    assert not lan.host.status()["active"]
    assert lan.stt.beams == [None]


def test_legacy_once_cannot_turn_into_always_listening(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="once")
    phone.until("listening")
    phone.say(5215)
    phone.until("idle")
    assert not lan.actions
    assert not any(m["type"] == "listening" for m in phone.items[2:])


def test_phone_can_enter_live_by_voice_after_tapping_once(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="once", voice_live=True)
    assert not phone.until("listening")["live"]
    phone.say(5215)  # «Включи режим диалога» обрабатывает сам Джарвис.
    assert phone.until("listening")["live"]
    assert not any(m["type"] in ("heard", "say", "result") for m in phone.items)
    phone.say(5212)
    assert phone.until("say")["text"] == "Сейчас 12:00"
    assert phone.until("listening")["live"]
    phone.say(5213)
    phone.until("idle")
    assert lan.actions == ["time"] and not lan.desktop.said
    assert lan.stt.beams == [None, 1, 1]
    phone.send("listen", id=2, mode="once", voice_live=True)
    assert not phone.until("listening")["live"]
    phone.say(5211, turn=2)
    phone.until("idle")
    assert lan.actions == ["time", "volume:40"]


@pytest.mark.parametrize("mode", ["once", "live"])
def test_openai_speech_by_request_and_voice_change(
    lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # Подменяем только клиента API. Запрос собирает обычный движок озвучки.
    calls: list[dict[str, Any]] = []
    clients: list[dict[str, Any]] = []
    pcm = np.arange(-18000, 18000, dtype="<i2").tobytes()

    def create(**params: Any) -> Any:
        calls.append(params)
        return SimpleNamespace(read=lambda: pcm)

    def client(**kw: Any) -> Any:
        clients.append(kw)
        return SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(create=create)))

    monkeypatch.setenv("OPENAI_API_KEY", "sk-phone-private")
    monkeypatch.setattr("openai.OpenAI", client)
    phone = lan.paired()
    tts = lan.config.tts
    tts.engine, tts.openai_voice = "openai", "marin"
    tts.openai_base_url = "https://private.example/v1"
    tts.openai_style, tts.rate, tts.volume = "Говори тихо", 1.2, 0.65
    phone.send("listen", mode=mode)
    phone.until("listening")
    phone.say(5212)
    reply = phone.until("say")
    assert (
        reply["pcm"]
        and reply["voice"] == "OpenAI · Marin"
        and reply["speed"] == 1.2
        and reply["volume"] == 0.65
    )
    phone.until("idle" if mode == "once" else "listening")
    assert not calls  # Старый клиент или выключенный динамик.
    for fields in [
        {"id": 8, "utterance": 1, "part": 0},
        {"utterance": 42, "part": 0},
        {"utterance": 1, "part": 2},
    ]:
        phone.send("audio", **fields)
    phone.send("ping")
    phone.until("pong")
    assert not calls
    received = bytearray()
    for part in range(3):
        phone.send("audio", utterance=1, part=part, text="Чужой текст", voice="echo", base_url="ignored")
        packet = phone.until("audio")
        assert packet["utterance"] == 1 and packet["part"] == part
        assert packet["hz"] == 24000 and packet["frames"] == len(pcm) // 2 and packet["end"] == (part == 2)
        received.extend(base64.b64decode(packet["pcm"], validate=True))
    assert received == pcm
    assert clients[0]["api_key"] == "sk-phone-private" and clients[0]["base_url"] == tts.openai_base_url
    assert calls == [
        dict(
            model=tts.openai_model,
            voice="marin",
            input="Сейчас 12:00",
            response_format="pcm",
            speed=1.2,
            instructions=tts.openai_style,
        )
    ]
    for private in [tts.openai_base_url, "sk-phone-private", tts.openai_style]:
        assert private not in json.dumps(phone.items, ensure_ascii=False)
    phone.send("played", utterance=1)
    phone.send("audio", utterance=1, part=0)
    phone.send("ping")
    phone.until("pong")
    assert len(calls) == 1 and not lan.desktop.said
    # Смена голоса на ПК действует и внутри того же диалога.
    tts.openai_voice = "cedar"
    turn = 1 if mode == "live" else 2
    if mode == "once":
        phone.send("listen", mode=mode, id=turn)
        phone.until("listening")
    phone.say(5212, turn=turn)
    assert phone.until("say")["voice"] == "OpenAI · Cedar"
    phone.send("audio", id=turn, utterance=2, part=0)
    assert phone.until("audio")["part"] == 0
    assert len(calls) == 2 and calls[1]["voice"] == "cedar"
    phone.send("stop", id=turn)
    phone.until("silence")


def test_muted_phone_default_voice_and_fallback(
    lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("openai.OpenAI", lambda **kw: pytest.fail("Запрос без ключа"))
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    for number in range(1, 4):
        if number == 2:
            lan.config.tts.engine = "openai"
        phone.say(5211)
        msg = phone.until("say")
        assert msg["pcm"] == (number != 1)
        phone.until("listening")
        if number == 1:
            phone.send("audio", utterance=number, part=0)  # «Дмитрий» уже в APK
        if number == 3:
            phone.send("audio", utterance=number, part=0)
            assert phone.until("audio")["fallback"] == msg["text"]
        phone.send("played", utterance=number)
        phone.send("ping")
        phone.until("pong")
    assert len([m for m in phone.items if m["type"] == "audio"]) == 1
    assert not lan.desktop.said


@pytest.mark.parametrize("how", ["stop", "played", "barge", "disconnect"])
def test_late_synthesis_cannot_play_after_cancellation(
    lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    started, release, done = threading.Event(), threading.Event(), threading.Event()

    def slow(text: str) -> tuple[np.ndarray, int]:
        started.set()
        release.wait(5)
        done.set()
        return np.ones(10, dtype=np.float32), 24000

    monkeypatch.setattr(
        "assistant.phone.speech.configured_engine", lambda cfg: SimpleNamespace(synthesize=slow)
    )
    lan.config.tts.engine = "openai"
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    phone.say(5212)
    phone.until("listening")
    phone.send("audio", utterance=1, part=0)
    assert started.wait(2)
    try:
        if how == "disconnect":
            phone.close()
            assert wait_until(lambda: not lan.host.status()["connected"])
        elif how == "barge":
            phone.say(5211)
            phone.until("silence")
            phone.until("listening")
        else:
            phone.send(how, utterance=1)
            phone.send("ping")
            phone.until("pong")
    finally:
        release.set()
    assert done.wait(2)
    if how != "disconnect":
        phone.send("audio", utterance=1, part=0)
        phone.send("ping")
        phone.until("pong")
    assert not any(m["type"] == "audio" for m in phone.items) and not lan.desktop.said


def test_live_barge_and_stop_keep_all_audio_on_same_connection(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    phone.say(5211)
    phone.until("say")  # озвучка продолжается до played
    phone.until("listening")
    phone.say(5212)
    phone.until("silence")
    assert phone.until("heard")["text"] == "Который час?"
    phone.until("listening")
    phone.say(5213)
    phone.until("idle")
    assert lan.actions == ["volume:40", "time"] and not lan.desktop.said
    assert lan.stt.beams == [1, 1, 1]


@pytest.mark.parametrize("mode", ["once", "live"])
def test_paired_phone_executes_direct_command_without_second_prompt(lan: SimpleNamespace, mode: str) -> None:
    phone = lan.paired()
    phone.send("listen", mode=mode)
    phone.until("listening")
    phone.say(5216)  # Другая команда с confirm: true по-прежнему зависит от настройки.
    assert phone.until("result")["ok"]
    assert lan.actions == ["time"] and not lan.desktop.said
    assert not any(item["type"] == "confirm" for item in phone.items)
    # На самом ПК та же команда по-прежнему запрашивает подтверждение.
    local = lan.pc._executor.confirmer
    assert not local.questions
    local.answer = False
    assert not lan.pc.handle_text("проверь часы").ok
    assert len(local.questions) == 1 and lan.actions == ["time"]


@pytest.mark.parametrize("mode", ["once", "live"])
@pytest.mark.parametrize("yes", [True, False])
def test_paired_phone_agent_requires_shutdown_approval_and_respects_prohibitions(
    lan: SimpleNamespace, tmp_path: Path, mode: str, yes: bool
) -> None:
    from tests.llm_fakes import text_reply, tool_reply
    from tests.test_agent import World

    world = World(
        tmp_path,
        [tool_reply(("shutdown", {})), tool_reply(("format_disk", {"drive": "C:"})), text_reply("Готово.")],
        confirm=False,
    )
    lan.model.agent = world.agent
    lan.stt.script[5250] = "Заверши работу машины"
    phone = lan.paired()
    phone.send("listen", mode=mode)
    phone.until("listening")
    phone.say(5250)
    prompt = phone.until("confirm")
    assert prompt["text"] == "Выключить компьютер?" and not world.calls
    phone.send("answer", question=prompt["question"], yes=yes)
    phone.until("result")
    assert world.calls == (["shutdown"] if yes else []) and not world.confirmer.questions
    assert world.request(2)[-1]["content"].startswith("Отказано политикой безопасности")
    assert sum(item["type"] == "confirm" for item in phone.items) == 1


@pytest.mark.parametrize("how", ["yes", "no", "disconnect", "stop", "revoke"])
@pytest.mark.parametrize("mode", ["once", "live"])
def test_phone_shutdown_always_asks_and_is_bound_to_question_and_device(
    lan: SimpleNamespace, how: str, mode: str
) -> None:
    phone = lan.paired()
    phone.send("listen", mode=mode, confirm_actions=False, save_choices=True)
    phone.until("listening")
    phone.say(5214)
    prompt = phone.until("confirm")
    assert prompt["text"] == "Выключить компьютер?"
    q = prompt["question"]
    phone.send("answer", question="wrong", yes=True)
    phone.send("save_answer", question=q, choice="save")
    phone.send("answer", id=2, question=q, yes=True)
    phone.send("ping")
    phone.until("pong")
    assert not lan.actions
    if how in ("yes", "no"):
        phone.send("answer", question=q, yes=how == "yes")
        phone.until("idle" if mode == "once" else "listening")
    elif how == "disconnect":
        phone.close()
    elif how == "revoke":
        lan.host.disable(forget=True)
    else:
        phone.send("stop")
        phone.until("idle")
    assert wait_until(lambda: not lan.pc.busy)
    assert lan.actions == (["shutdown"] if how == "yes" else [])


@pytest.mark.parametrize("value", [5214, 5216])
def test_enabled_phone_confirmation_asks_once(lan: SimpleNamespace, value: int) -> None:
    lan.config.general.confirm_phone_actions = True
    phone = lan.paired()
    phone.send("listen", mode="once", confirm_actions=False)
    phone.until("listening")
    phone.say(value)
    q = phone.until("confirm")["question"]
    phone.send("answer", question=q, yes=False)
    phone.until("idle")
    assert not lan.actions
    assert sum(m["type"] == "confirm" for m in phone.items) == 1


@pytest.mark.parametrize("mode", ["once", "live"])
def test_phone_answers_each_save_question_separately(lan: SimpleNamespace, mode: str) -> None:
    phone = lan.paired()
    phone.send("listen", mode=mode, save_choices=True)
    phone.until("listening")
    phone.say(5217)
    first = phone.until("save")
    assert "Файл 1.txt" in first["text"]
    token = first["question"]
    phone.send("answer", question=token, yes=False)  # отказ в выключении не равносилен потере файла
    phone.send("save_answer", question=token, choice="discard", id=2)
    phone.send("save_answer", question="старый", choice="discard")
    phone.send("save_answer", question=token, choice="maybe")
    phone.send("ping")
    phone.until("pong")
    assert not lan.windows.invocations
    phone.send("save_answer", question=token, choice="save")
    second = phone.until("save")
    assert "Файл 2.txt" in second["text"] and token != second["question"]
    assert lan.windows.invocations == [(1001, "Сохранить")]
    phone.send("save_answer", question=token, choice="save")
    phone.send("save_answer", question=second["question"], choice="discard")
    result = phone.until("result")
    assert result["ok"] and "Файл" not in result["text"]
    assert lan.windows.invocations == [(1001, "Сохранить"), (1002, "Не сохранять")]
    assert not lan.desktop.said


@pytest.mark.parametrize("how", ["stop", "disconnect", "leave", "desktop"])
def test_interrupted_save_leaves_document_alone(lan: SimpleNamespace, how: str) -> None:
    del lan.windows.windows[2]
    phone = lan.paired()
    phone.send("listen", mode="once", save_choices=True)
    phone.until("listening")
    phone.say(5217)
    token = phone.until("save")["question"]
    if how == "disconnect":
        phone.close()
    elif how == "stop":
        phone.send("stop")
        phone.send("save_answer", question=token, choice="discard")
        phone.until("idle")
    elif how == "desktop":
        lan.windows.closed.update([1, 1001])
        assert phone.until("confirmed")["question"] == token
        phone.send("save_answer", question=token, choice="discard")
        phone.until("idle")
    else:
        phone.send("save_answer", question=token, choice="leave")
        assert "осталось" in phone.until("result")["text"]
    assert wait_until(lambda: not lan.pc.busy) and not lan.windows.invocations


def test_old_android_leaves_questions_on_pc(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="once")
    phone.until("listening")
    phone.say(5217)
    assert "осталось" in phone.until("result")["text"]
    assert lan.windows.requests == [1, 2] and not lan.windows.read
    assert not any(item["type"] == "save" for item in phone.items)


def test_timeout_never_confirms() -> None:
    prompt = PhoneConfirmation(lambda data: None, timeout=0.01, ask=False)
    assert not prompt.confirm("Выполнить?")
    assert prompt.choose_save("Сохранить?", lambda: True) == "leave"


def test_stopped_phone_cannot_authorize_a_late_step() -> None:
    direct = PhoneConfirmation(lambda data: pytest.fail("Неожиданный вопрос"), ask=False)
    direct.cancel()
    assert not direct.confirm("Выполнить?")
    assert not direct.confirm_optional("Выполнить?")


def test_disconnect_while_recognizing_discards_late_command(lan: SimpleNamespace) -> None:
    started = threading.Event()
    release = threading.Event()
    normal = lan.stt.transcribe

    def paused(*args: Any, **kwargs: Any) -> Any:
        started.set()
        release.wait(5)
        return normal(*args, **kwargs)

    lan.stt.transcribe = paused
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    phone.say(5211)
    assert started.wait(3)
    phone.close()
    assert wait_until(lambda: not lan.host.status()["connected"])
    release.set()
    lan.host.disable()
    assert not lan.actions


@pytest.mark.parametrize(
    "packet",
    [
        b"\x00\x00\x00\x00",
        struct.pack("!I", 999999),
        encode({"type": "command", "text": "открой файл", "id": 1}),
    ],
)
def test_protocol_rejects_bad_frames_and_direct_commands(lan: SimpleNamespace, packet: bytes) -> None:
    phone = lan.paired()
    phone.sock.sendall(packet)
    with pytest.raises((EOFError, ConnectionError)):
        phone.until("result")
    assert not lan.actions


@pytest.mark.parametrize("finish", ["end", "resume", "stop", "disconnect"])
def test_live_phone_waits_for_confirmed_end_even_if_whisper_is_ready(
    lan: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str
) -> None:
    from assistant.stt.whisper_stt import Transcript, WhisperSTT

    ready = threading.Event()
    beams = []

    def decode(audio: np.ndarray, beam_size: int) -> Transcript:
        beams.append(beam_size)
        ready.set()
        return Transcript("Который час?" if finish == "end" or 5212 in audio else "Выключи компьютер", 1)

    lan.model.stt = WhisperSTT(lan.config.stt, tmp_path)
    monkeypatch.setattr(lan.model.stt, "_transcribe", decode)
    phone = lan.paired()
    phone.send("listen", mode="live")
    assert phone.until("listening")["live"]
    phone.audio(np.concatenate([speech(5214, 640), silence(224)]))
    assert ready.wait(2)
    phone.send("ping")
    phone.until("pong")
    assert beams == [1] and not lan.actions
    assert not any(m["type"] in {"heard", "confirm", "result", "say"} for m in phone.items)
    if finish == "stop":
        phone.send("stop")
        phone.until("idle")
    elif finish == "disconnect":
        phone.close()
        assert wait_until(lambda: not lan.host.status()["active"])
    else:
        if finish == "resume":
            ready.clear()
            phone.audio(np.concatenate([speech(5212, 640), silence(224)]))
            assert ready.wait(2)
            phone.send("ping")
            phone.until("pong")
            assert beams == [1, 1] and not lan.actions
            assert not any(m["type"] in {"heard", "confirm", "result", "say"} for m in phone.items)
        phone.audio(silence(320))
        assert phone.until("heard")["text"] == "Который час?"
        assert phone.until("result")["ok"]
        assert phone.until("listening")["live"]
    assert beams == ([1, 1] if finish == "resume" else [1])
    assert lan.actions == (["time"] if finish in ("resume", "end") else [])
    assert not any(m["type"] == "confirm" for m in phone.items)


def test_live_screen_can_be_toggled_without_losing_the_phone_conversation(
    lan: SimpleNamespace, tmp_path: Path
) -> None:
    from tests.llm_fakes import text_reply
    from tests.test_agent import Frames, World

    frames = Frames()
    world = World(
        tmp_path,
        [text_reply("Да."), text_reply("Хорошо."), text_reply("Ок.")],
        snapshot=frames,
        profiles={"ollama": {"vision": True}},
    )
    lan.model.agent = world.agent
    lan.stt.script.update({5250: "Куда нажать?", 5251: "Зачем?", 5252: "А теперь?"})
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    for number, automatic in enumerate([True, False, True]):
        lan.config.llm.auto_screen = automatic
        lan.host.refresh_screen()
        # Не ждём следующей проверки связи. Телефон сразу знает, что уйдёт с новой репликой.
        assert phone.until("pong") == {"type": "pong", "screen_mode": "image" if automatic else "request"}
        phone.say(5250 + number)
        phone.until("result")
        assert phone.until("listening")["live"]
        messages = str(world.request(number))
        assert "Куда нажать?" in messages
        assert messages.count("image/jpeg") == int(automatic)
        if number:
            assert "Заголовок-1" not in messages
    assert frames.modes == [True, True] and "Заголовок-2" in messages
    assert not any(m["type"] == "idle" for m in phone.items)


def test_paired_phone_sees_only_current_screen_mode(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    assert phone.items[-1]["screen_mode"] == "image"
    lan.config.llm.active.vision = False
    phone.send("ping")
    assert phone.until("pong") == {"type": "pong", "screen_mode": "text"}
    lan.config.llm.auto_screen = False
    phone.send("ping")
    assert phone.until("pong")["screen_mode"] == "request"
    lan.config.llm.enabled = False
    phone.send("ping")
    assert phone.until("pong")["screen_mode"] == "off"


@pytest.mark.parametrize("mode", ["once", "live"])
def test_phone_sends_a_fresh_screen_per_model_phrase(lan: SimpleNamespace, tmp_path: Path, mode: str) -> None:
    from tests.llm_fakes import text_reply
    from tests.test_agent import Frames, World

    frames = Frames()
    world = World(
        tmp_path,
        [text_reply("Да."), text_reply("Нет.")],
        profiles={"ollama": {"vision": True}},
        snapshot=frames,
    )
    lan.model.agent = world.agent
    lan.stt.script.update({5250: "Куда нажать?", 5251: "А теперь?"})
    phone = lan.paired()
    phone.send("listen", mode=mode)
    assert phone.until("listening")["screen_mode"] == "image" and not frames.modes
    phone.say(5250)
    phone.until("result")
    assert frames.modes == [True]
    assert "Заголовок-1" in str(world.request(0)) and "image/jpeg" in str(world.request(0))
    if mode == "live":
        phone.until("listening")
        phone.say(5211)
        phone.until("result")
        assert frames.modes == [True] and lan.actions == ["volume:40"]
        phone.until("listening")
        phone.say(5251)
        phone.until("result")
        assert frames.modes == [True, True]
        assert "Заголовок-2" in str(world.request(1)) and "Заголовок-1" not in str(world.request(1))
        assert str(world.request(1)).count("image/jpeg") == 1
    assert "Заголовок" not in str(phone.items) and "image/jpeg" not in str(phone.items)


@pytest.mark.parametrize("ask", [False, True])
def test_paired_phone_uses_its_own_powershell_switch(lan: SimpleNamespace, tmp_path: Path, ask: bool) -> None:
    from tests.llm_fakes import text_reply, tool_reply
    from tests.test_agent import World, fake_shell

    lan.config.general.confirm_phone_actions = ask
    world = World(
        tmp_path,
        [
            tool_reply(("run_shell", {"command": "Get-Date"})),
            tool_reply(("run_shell", {"command": "Stop-Computer"})),
            tool_reply(("run_shell", {"command": "format D:"})),
            text_reply("Ок."),
        ],
    )
    world.executor.policy.confirm_powershell = not ask
    fake_shell(world)
    lan.model.agent = world.agent
    lan.stt.script[5250] = "Скажи дату"
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    phone.say(5250)
    if ask:
        question = phone.until("confirm")
        assert "Get-Date" in question["text"] and not world.calls
        phone.send("answer", question=question["question"], yes=False)
    prompt = phone.until("confirm")
    assert prompt["text"].startswith("Выключить компьютер?")
    phone.send("answer", question=prompt["question"], yes=False)
    phone.until("result")
    assert len(world.calls) == int(not ask) and not world.confirmer.questions
    assert sum(m["type"] == "confirm" for m in phone.items) == 1 + int(ask)
    assert world.request(3)[-1]["content"].startswith("Отказано политикой безопасности")


@pytest.mark.parametrize("mode", ["once", "live"])
@pytest.mark.parametrize("ask", [False, True])
def test_phone_model_gets_only_requested_screen(
    lan: SimpleNamespace, tmp_path: Path, mode: str, ask: bool
) -> None:
    from tests.test_agent import screen_world

    world, shots = screen_world(tmp_path, vision=True)
    lan.config.llm.auto_screen = False
    lan.model.agent = world.agent
    phrase = "Что сейчас на экране?" if ask else "Расскажи о море"
    lan.stt.script[5250] = phrase
    phone = lan.paired()
    phone.send("listen", mode=mode)
    phone.until("listening")
    phone.say(5250)
    assert phone.until("heard")["text"] == phrase
    phone.until("result")
    assert phrase in str(world.request(0))
    assert shots.taken == int(ask)
    assert ("data:image/jpeg" in str(world.request(1))) == ask
    if mode == "live":
        phone.until("listening")
        lan.stt.script[5251] = "Что дальше?"
        phone.say(5251)
        phone.until("result")
        assert "data:image/jpeg" not in str(world.request(2))
        assert "Окно «Блокнот»" not in str(world.request(2))


def test_stop_before_phone_enters_pipeline(lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    handle = Pipeline.handle_text

    def delayed(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(5)
        return handle(*args, **kwargs)

    monkeypatch.setattr(Pipeline, "handle_text", delayed)
    phone = lan.paired()
    phone.send("listen", mode="once")
    phone.until("listening")
    phone.say(5211)
    assert entered.wait(3)
    lan.host.interrupt()
    release.set()
    assert phone.until("idle")["cancelled"]
    assert lan.actions == []


def test_stop_while_queued_behind_desktop(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    with lan.pc._lock:
        phone.send("listen", mode="live")
        phone.until("listening")
        phone.say(5211)
        phone.until("processing")
        lan.host.interrupt()
    assert phone.until("idle")["cancelled"]
    assert not lan.actions
    phone.send("listen", mode="once", id=2)
    phone.until("listening")
    phone.send("stop", id=1)  # запоздалая отмена прежнего запроса
    phone.say(5212, turn=2)
    phone.until("idle")
    assert lan.actions == ["time"]


def test_network_removed_cancels_waiting_phone(lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    phone = lan.paired()
    phone.send("listen", mode="live")
    phone.until("listening")
    monkeypatch.setattr(server, "interfaces", lambda: [])
    assert wait_until(lambda: not lan.host.status()["enabled"], timeout=5)
    assert wait_until(lambda: not lan.host.status()["connected"])
    assert "адрес изменился" in lan.host.status()["error"]


def test_disable_cuts_off_idle_and_unauthenticated_connections(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    stranger = lan.client()
    lan.host.disable()
    assert not lan.host.status()["connected"] and not lan.host.enabled
    for entry in [phone, stranger]:
        with pytest.raises((EOFError, ConnectionError, OSError)):
            entry.until("pong")
    lan.host.enable("127.0.0.1")
    assert lan.host.enabled and lan.host.access.paired


def task_state(phone: Client, phase: str) -> dict[str, Any]:
    for _ in range(12):
        view = phone.until("live_task")["task"]
        if view["phase"] == phase:
            return view
    raise AssertionError(phone.items)


def test_live_controls_bound_to_authenticated_turn_task_and_step(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    assert phone.items[-1]["live_controls"] is True
    phone.send("listen", mode="live", live_controls=True, live_mode="guide")
    phone.until("listening")
    phone.say(5214)
    task = task_state(phone, "guide")
    assert task["mode"] == "guide" and task["index"] == 1
    assert lan.pc.live.snapshot()["origin"] == "phone"
    assert lan.pc.live.active_request() == task["id"]
    phone.send("live_control", task="old", action="steer", text="Громкость на сорок")
    phone.send("live_control", task=task["id"], action="next", index=2)
    phone.send("live_control", task=task["id"], action="pause")
    assert task_state(phone, "paused")["id"] == task["id"]
    assert lan.pc.live.control(task["id"], "resume")
    assert task_state(phone, "guide")["index"] == 1
    phone.send("live_control", task=task["id"], action="next", index=1)
    assert phone.until("result")["ok"]
    assert not lan.actions and not any(item["type"] == "confirm" for item in phone.items)
    assert "origin" not in lan.pc.live.snapshot()
    assert not lan.pc.live.active_request()


def test_phone_can_steer_and_stop_guide_without_executing(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="guide")
    phone.until("listening")
    phone.say(5211)
    first = task_state(phone, "guide")
    phone.send("live_control", task=first["id"], action="steer", text="Который час?")
    second = task_state(phone, "guide")
    assert second["id"] != first["id"] and second["steps"] != first["steps"]
    phone.send("live_control", task=second["id"], action="stop")
    assert task_state(phone, "cancelled")["id"] == second["id"]
    assert not phone.until("result")["ok"] and not lan.actions
    phone.until("listening")


def test_phone_preview_no_side_effects_and_disconnect_unlocks_pc(lan: SimpleNamespace) -> None:
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="plan")
    phone.until("listening")
    phone.say(5214)
    assert "План без выполнения" in phone.until("result")["text"] and not lan.actions
    phone.send("stop")
    phone.until("idle")
    phone.send("listen", id=2, mode="live", live_controls=True, live_mode="guide")
    phone.until("listening")
    phone.say(5211, turn=2)
    task_state(phone, "guide")
    phone.close()
    assert wait_until(lambda: not lan.pc.busy) and not lan.actions


@pytest.mark.parametrize("name", ["Отправить", "Удалить", "Оплатить"])
def test_live_phone_plan_rechecks_risk_after_pause(lan: SimpleNamespace, name: str) -> None:
    from tests.llm_fakes import tool_reply
    from tests.test_live_plan import World, plan, step
    from tests.test_screen import element

    disguised = {**step(1, name), "title": "Продолжить", "risky": False}
    lan.config.llm.live_view = "image"
    w = World(tool_reply(("run_plan", plan(disguised))), vision=True)
    button = element("Button", name, 5, 5)
    w.desktop.elements = [button]
    lan.model.agent = w.agent
    lan.stt.script[5253] = "Сделай следующий шаг"
    assert not lan.config.general.confirm_phone_actions
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    phone.until("listening")
    phone.say(5253)
    first = phone.until("confirm")
    request = lan.pc.live.snapshot()["id"]
    assert request and name in first["text"] and not w.desktop.pressed
    phone.send("live_control", task=request, action="pause")
    assert task_state(phone, "paused")["id"] == request
    phone.send("live_control", task=request, action="resume")
    second = phone.until("confirm")
    assert second["question"] != first["question"] and name in second["text"]
    phone.send("answer", question=first["question"], yes=True)
    phone.send("answer", question=second["question"], yes=False)
    assert not phone.until("result")["ok"]
    assert not w.desktop.pressed and not w.ask.questions and w.desktop.frames == 1


@pytest.mark.parametrize("ask", [False, True])
def test_live_phone_navigation_then_send_needs_one_question(lan: SimpleNamespace, ask: bool) -> None:
    from tests.llm_fakes import tool_reply
    from tests.test_live_plan import World, coordinate_click, plan
    from tests.test_screen import element

    actions = plan(coordinate_click(), coordinate_click("Далее", at=[150, 40]))
    lan.config.llm.live_view = "image"
    w = World(tool_reply(("run_plan", actions)), vision=True)
    w.desktop.elements = [element("Button", "Поиск", -590, 30), element("Button", "Отправить", -465, 30)]
    lan.model.agent = w.agent
    lan.stt.script[5253] = "Найди чат и отправь сообщение"
    lan.config.general.confirm_phone_actions = ask
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    phone.until("listening")
    phone.say(5253)
    question = phone.until("confirm")
    assert "Отправить" in question["text"]
    assert w.desktop.clicks == [(-580, 40, "left", False)]
    phone.send("answer", question=question["question"], yes=False)
    assert not phone.until("result")["ok"]
    assert len(w.desktop.clicks) == 1 and not w.ask.questions
    assert sum(m["type"] == "confirm" for m in phone.items) == 1


@pytest.mark.parametrize(
    "access_mode,listen,asks",
    [("full", "once", True), ("full", "live", False), ("month", "live", False), ("ask", "live", True)],
)
def test_phone_live_uses_pc_permission_only_in_live(
    lan: SimpleNamespace, access_mode: str, listen: str, asks: bool
) -> None:
    lan.config.general.confirm_phone_actions = True
    phone = lan.paired()
    # Меняем разрешение после подключения. Значения из сообщения телефона его не меняют.
    lan.pc._executor.policy.live_access = LiveAccess().select(access_mode)
    phone.send("listen", mode=listen, live_controls=True, live_access="full")
    phone.until("listening")
    phone.say(5216)  # Локальная команда с confirm: true.
    if asks:
        question = phone.until("confirm")
        phone.send("answer", question=question["question"], yes=False)
    assert phone.until("result")["ok"] != asks
    assert lan.actions == ([] if asks else ["time"])
    assert sum(m["type"] == "confirm" for m in phone.items) == int(asks)


def test_phone_month_expires_inside_same_live_session(
    lan: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000
    monkeypatch.setattr("assistant.live.access.time", lambda: now)
    lan.config.general.confirm_phone_actions = True
    grant = LiveAccess().select("month")
    lan.pc._executor.policy.live_access = grant
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    phone.until("listening")
    now = grant.expires_at - 1
    phone.say(5216)
    assert phone.until("result")["ok"]
    assert phone.until("listening")["live"]
    assert lan.actions == ["time"] and not any(m["type"] == "confirm" for m in phone.items)
    now = grant.expires_at
    phone.say(5216)
    question = phone.until("confirm")
    phone.send("answer", question=question["question"], yes=False)
    assert not phone.until("result")["ok"]
    assert lan.actions == ["time"]


@pytest.mark.parametrize("access_mode", ["month", "full"])
@pytest.mark.parametrize("approve", [False, True])
def test_phone_full_live_sends_without_prompt_but_asks_before_restart(
    lan: SimpleNamespace, access_mode: str, approve: bool
) -> None:
    from tests.llm_fakes import text_reply, tool_reply
    from tests.test_live_plan import World, coordinate_click, plan
    from tests.test_screen import element

    actions = plan(coordinate_click("Отправить", risky=True), coordinate_click("Далее", at=[150, 40]))
    lan.config.llm.live_view = "image"
    w = World(tool_reply(("run_plan", actions)), text_reply("Готово."), vision=True)
    w.desktop.elements = [
        element("Button", "Отправить", -590, 30),
        element("Button", "Перезагрузка", -465, 30),
    ]
    lan.model.agent = w.agent
    lan.stt.script[5253] = "Отправь сообщение и перезагрузи компьютер"
    w.executor.policy.live_access = LiveAccess().select(access_mode)
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    phone.until("listening")
    phone.say(5253)
    question = phone.until("confirm")
    assert question["text"].startswith("Перезагрузить компьютер?")
    assert w.desktop.clicks == [(-580, 40, "left", False)]
    phone.send("answer", question=question["question"], yes=approve)
    assert phone.until("result")["ok"] == approve
    assert sum(m["type"] == "confirm" for m in phone.items) == 1 and not w.ask.questions
    assert w.desktop.clicks[1:] == ([(-450, 40, "left", False)] if approve else [])


def test_phone_live_uses_fresh_screen_without_second_utterance(lan: SimpleNamespace) -> None:
    from tests.llm_fakes import tool_reply
    from tests.test_live_plan import FIRST, SECOND, TWO, World

    lan.config.llm.live_view = "image"
    w = World(tool_reply(("refresh_screen", {"wait_ms": 0})), tool_reply(("run_plan", TWO)), vision=True)
    lan.model.agent = w.agent
    lan.stt.script[5253] = "Включи сетку и примени параметры"
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    phone.until("listening")
    phone.say(5253)
    assert phone.until("result")["ok"]
    assert phone.until("listening")["live"]
    assert sum(m["type"] == "heard" for m in phone.items) == 1
    assert w.desktop.pressed == [FIRST, SECOND] and w.desktop.frames == 2
    assert len(w.fake.requests) == 2 and "data:image/" in str(w.fake.requests[1]["messages"])
    assert "data:image/" not in str(phone.items)


def test_phone_live_uses_pc_view_and_handles_a_new_button_in_one_plan(lan: SimpleNamespace) -> None:
    from tests.llm_fakes import tool_reply
    from tests.test_live_fast import reveal
    from tests.test_live_plan import FIRST, SECOND, World

    w = World(tool_reply(("run_plan", reveal())), vision=True)
    w.desktop.elements = [FIRST]

    def show_button() -> None:
        w.desktop.elements.append(SECOND)
        w.desktop.after = None

    w.desktop.after = show_button
    lan.model.agent = w.agent
    lan.stt.script[5253] = "Включи сетку и примени параметры"
    phone = lan.paired()
    phone.send("listen", mode="live", live_controls=True, live_mode="act")
    assert phone.until("listening")["live"]
    assert lan.config.llm.live_view == w.agent.settings.live_view == "auto"
    phone.say(5253)
    assert phone.until("result")["ok"]
    assert phone.until("listening")["live"]
    assert w.desktop.pressed == [FIRST, SECOND] and not w.desktop.frames and len(w.fake.requests) == 1
    assert "data:image/" not in str(w.fake.requests) + str(phone.items)
    lan.config.llm.live_view = "tree"
    lan.host.refresh_screen()
    assert phone.until("pong")["screen_mode"] == "text"
    assert w.agent.settings.live_view == "tree"
    lan.config.llm.live_view = "image"
    lan.host.refresh_screen()
    assert phone.until("pong")["screen_mode"] == "image"
    assert w.agent.settings.live_view == "image"
