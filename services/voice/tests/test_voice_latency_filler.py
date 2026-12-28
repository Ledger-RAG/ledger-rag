"""A spoken filler never stands in for the reply's own audio in the latency record.

Runs the production session (Pipecat TTS contexts, output transport, socket writes)
with a scripted TTS and engine.
"""

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import Frame, TTSAudioRawFrame
from test_voice_app import (
    SECRET,
    FakeSTT,
    FakeTTS,
    _send_twilio_audio,
    _tracked_session,
    settings,
    start_message,
)

from ledger_voice import app as app_module
from ledger_voice import dialog
from ledger_voice.app import create_app
from ledger_voice.engine import EngineClient
from ledger_voice.tokens import mint

ANSWER = "Revenue was 120 million in 2024."


class ScriptedTTS(FakeTTS):
    """``seconds`` of audio per text, after ``delay`` of synthesis time."""

    def __init__(self, *, filler_delay: float, filler_seconds: float) -> None:
        super().__init__()
        self._filler = (filler_delay, filler_seconds)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        self.spoken_texts.append(text)
        delay, seconds = self._filler if text == dialog.FILLER_PROMPT else (0.0, 0.1)
        await asyncio.sleep(delay)
        pcm = np.full(160, 1000, dtype=np.int16).tobytes()  # 20 ms
        for _ in range(round(seconds / 0.02)):
            yield TTSAudioRawFrame(
                audio=pcm, sample_rate=8000, num_channels=1, context_id=context_id
            )


def _turn_record(
    monkeypatch: pytest.MonkeyPatch, tts: ScriptedTTS, *, engine_seconds: float
) -> dict[str, Any]:
    logged: list[tuple[str, dict[str, Any]]] = []

    class SpyLogger:
        def info(self, event: str, **fields: Any) -> None:
            logged.append((event, fields))

        warning = error = info

    async def respond(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(engine_seconds)
        body = {"answer": ANSWER, "abstained": False, "profile": "voice", "request_id": "r"}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(app_module, "logger", SpyLogger())
    cfg = settings(twilio_account_sid="", engine_filler_seconds=0.1)
    runner, _, finished = _tracked_session()
    app = create_app(
        cfg,
        run_session=runner,
        engine=EngineClient(cfg, httpx.MockTransport(respond)),
        make_speech=lambda _s: (FakeSTT(), tts),
    )
    call_sid = "CA" + "8" * 32
    with TestClient(app) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
            _send_twilio_audio(ws, "MZ" + "3" * 32, tone_ms=400, silence_ms=400)
            deadline = time.monotonic() + 5.0
            while not any(event == "voice_turn_latency" for event, _ in logged):
                assert time.monotonic() < deadline, "no latency record"
                message = json.loads(ws.receive_text())
                assert message["event"] in ("media", "clear"), "internal marks stay internal"
            ws.close(1000)
            assert finished.wait(timeout=3.0)
    assert tts.spoken_texts == [dialog.FILLER_PROMPT, ANSWER]
    (record,) = [fields for event, fields in logged if event == "voice_turn_latency"]
    return record


def test_queued_filler_audio_is_not_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    # The engine replies at 0.4 s while 1.5 s of filler is still playing out.
    tts = ScriptedTTS(filler_delay=0.0, filler_seconds=1.5)
    record = _turn_record(monkeypatch, tts, engine_seconds=0.4)

    assert record["filler"] is True
    assert record["transport_ms"] > 500
    assert record["server_ms"] > record["engine_ms"] + 700
    assert 0 < record["first_sound_ms"] < record["server_ms"] - 700


def test_late_filler_synthesis_is_not_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    # The filler's audio is only synthesized after the engine has already replied.
    tts = ScriptedTTS(filler_delay=0.8, filler_seconds=0.4)
    record = _turn_record(monkeypatch, tts, engine_seconds=0.3)

    assert record["filler"] is True
    assert record["tts_first_byte_ms"] > 400
    assert record["server_ms"] >= record["first_sound_ms"] + 300
