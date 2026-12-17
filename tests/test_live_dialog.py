"""Live режим с настоящими потоками голосового цикла, конвейера и потокового клиента."""

from __future__ import annotations

import queue
from pathlib import Path

import numpy as np

from assistant.audio.vad import SpeechSegmenter
from assistant.config import LlmConfig
from assistant.llm.agent import Agent
from assistant.llm.client import LlmClient
from assistant.nlu.normalize import Normalizer
from assistant.voice import VoiceLoop, VoiceSettings, VoiceState
from tests.conftest import wait_until
from tests.llm_fakes import FakeOpenAI, SilentStream, factory_for, text_reply, tool_reply
from tests.test_pipeline import build
from tests.voice_fakes import FakeSpeech, FakeSTT, FakeVAD, blocks, silence, speech


class Microphone:
    def __init__(self) -> None:
        self.samples: queue.Queue[np.ndarray] = queue.Queue()

    def say(self, value: int) -> None:
        for block in blocks(np.concatenate([speech(value, 800), silence(704)])):
            self.samples.put(block)

    def read(self, timeout: float) -> np.ndarray | None:
        try:
            return self.samples.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        while not self.samples.empty():
            self.samples.get_nowait()


def test_barge_in_discards_late_tool_call_but_remembers_interrupted_question(tmp_path: Path) -> None:
    pipeline, speaker, actions = build(tmp_path)
    late = SilentStream(tool_reply(("set_volume", {"percent": 55})))
    server = FakeOpenAI([late, text_reply("Если коротко, да."), text_reply("Новый диалог.")])
    settings = LlmConfig(profile="opencode_go")

    def client() -> LlmClient:
        return LlmClient(settings, factory=factory_for(server), api_key="oc_sk_for_tests")

    pipeline.set_agent(Agent(settings, pipeline._executor, speaker, client_factory=client))
    mic = Microphone()
    loop = VoiceLoop(
        source=mic,
        vad=FakeVAD(),
        segmenter=SpeechSegmenter(),
        spotter=None,
        stt=FakeSTT({5001: "Расскажи о полёте на Луну", 5002: "Только покороче", 5003: "Ты здесь?"}),
        handle_text=lambda text, conf: pipeline.handle_text(text, "voice", conf, live=loop.live),
        speech=FakeSpeech(),
        normalizer=Normalizer(),
        settings=VoiceSettings(followup_seconds=0),
        on_barge=pipeline.cancel,
        on_live_start=pipeline.forget,
        on_stop=pipeline.stop,
    )
    pipeline.on_stop.append(loop.interrupt)
    loop.start()
    try:
        loop.start_live()
        assert wait_until(lambda: loop.state is VoiceState.LISTENING)
        mic.say(5001)
        assert wait_until(lambda: len(server.requests) == 1)
        session = server.client_kwargs["default_headers"]["x-opencode-session"]
        mic.say(5002)
        assert wait_until(lambda: speaker.said == ["Если коротко, да."])
        assert "полёте на Луну" in str(server.requests[1]["messages"])
        assert "Только покороче" in str(server.requests[1]["messages"])
        assert server.client_kwargs["default_headers"]["x-opencode-session"] == session
        late.release.set()
        assert wait_until(lambda: late.closed)
        assert not actions and len(server.requests) == 2 and loop.live

        pipeline.stop()
        assert wait_until(lambda: not loop.live and loop.state is VoiceState.IDLE)
        loop.start_live()
        assert wait_until(lambda: loop.state is VoiceState.LISTENING)
        mic.say(5003)
        assert wait_until(lambda: "Новый диалог." in speaker.said)
        assert "полёте на Луну" not in str(server.requests[2]["messages"])
        assert server.client_kwargs["default_headers"]["x-opencode-session"] != session
    finally:
        late.release.set()
        loop.close()
