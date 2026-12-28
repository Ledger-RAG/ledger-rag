"""Failures a caller must hear about, and the public webhook's bounds."""

import json
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pipecat.audio.turn.smart_turn import local_smart_turn_v3
from pipecat.frames.frames import BotStartedSpeakingFrame, TTSSpeakFrame
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.tests.utils import SleepFrame, run_test
from starlette.websockets import WebSocketDisconnect
from test_voice_app import (
    SECRET,
    FakeSTT,
    FakeTTS,
    Sessions,
    _drain_until_close,
    _send_twilio_audio,
    call,
    settings,
    signed,
    start_message,
)

from ledger_voice import app as app_module
from ledger_voice import dialog
from ledger_voice.answer import EngineAnswerProcessor
from ledger_voice.app import create_app
from ledger_voice.engine import EngineClient
from ledger_voice.tokens import TokenVerifier, mint

STREAM = "MZ" + "3" * 32
PERSON = "+15552223333"


def _engine(cfg: Any) -> EngineClient:
    answer = {"answer": "It was 5.", "abstained": False, "profile": "voice", "request_id": "r"}
    return EngineClient(cfg, httpx.MockTransport(lambda _r: httpx.Response(200, json=answer)))


@pytest.mark.parametrize("broken", ["stt", "tts"])
def test_a_dead_speech_service_ends_the_stream_instead_of_leaving_silence(
    broken: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[str] = []

    class SpyLogger:
        def info(self, event: str, **fields: Any) -> None:
            logged.append(f"{event} {fields.get('outcome', '')}".strip())

        warning = error = info

    monkeypatch.setattr(app_module, "logger", SpyLogger())

    def speech(_settings: Any) -> tuple[Any, Any]:
        # A closed local port: no traffic leaves this machine.
        if broken == "stt":
            return (
                ElevenLabsRealtimeSTTService(api_key="k", base_url="127.0.0.1:9", sample_rate=8000),
                FakeTTS(),
            )
        return FakeSTT(), ElevenLabsTTSService(
            api_key="k",
            url="ws://127.0.0.1:9",
            sample_rate=8000,
            settings=ElevenLabsTTSService.Settings(voice="v", model="eleven_flash_v2_5"),
        )

    cfg = settings(twilio_account_sid="", greeting="Hello.")
    app = create_app(cfg, engine=_engine(cfg), make_speech=speech)
    sid = "CA" + "1" * 32
    began = time.monotonic()
    with TestClient(app) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(mint(SECRET, sid, 60), sid))
            _send_twilio_audio(ws, STREAM, tone_ms=400, silence_ms=400)
            _drain_until_close(ws)
    assert time.monotonic() - began < 30  # not the 120 s idle hang-up
    assert f"voice_speech_failed {broken}_failed" in logged


def test_the_caller_is_greeted_when_the_stream_connects() -> None:
    tts = FakeTTS()
    cfg = settings(twilio_account_sid="", greeting="Hello from the test line.")
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200)

    engine = EngineClient(cfg, httpx.MockTransport(handler))
    app = create_app(cfg, engine=engine, make_speech=lambda _s: (FakeSTT(), tts))
    sid = "CA" + "2" * 32
    with TestClient(app) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(mint(SECRET, sid, 60), sid))
            assert json.loads(ws.receive_text())["event"] == "media"
            ws.close(1000)
    assert tts.spoken_texts == ["Hello from the test line."]
    assert paths == ["/health/live"]  # a connection is open before the first question


def test_turn_taking_settings_reach_the_turn_model(monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[float] = []
    original = local_smart_turn_v3.LocalSmartTurnAnalyzerV3

    def analyzer(*, params: Any) -> Any:
        used.append(params.stop_secs)
        return original(params=params)

    monkeypatch.setattr(local_smart_turn_v3, "LocalSmartTurnAnalyzerV3", analyzer)
    cfg = settings(twilio_account_sid="", turn_stop_seconds=0.9)
    app = create_app(cfg, engine=_engine(cfg), make_speech=lambda _s: (FakeSTT(), FakeTTS()))
    sid = "CA" + "4" * 32
    with TestClient(app) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(mint(SECRET, sid, 60), sid))
            ws.close(1000)
    assert used == [0.9]


@pytest.mark.parametrize(("said", "hang_ups"), [("Let me speak to an agent", 0), ("Goodbye", 1)])
def test_a_transfer_leaves_the_call_up_and_a_goodbye_ends_it(
    said: str, hang_ups: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    ended: list[bool] = []

    async def hang_up(_serializer: Any) -> None:
        ended.append(True)  # in place of Twilio's REST API

    monkeypatch.setattr(TwilioFrameSerializer, "_hang_up_call", hang_up)
    tts = FakeTTS()
    cfg = settings(transfer_number=PERSON)
    app = create_app(
        cfg,
        engine=_engine(cfg),
        make_speech=lambda _s: (FakeSTT(said), tts),
    )
    sid = "CA" + "3" * 32
    with TestClient(app) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(mint(SECRET, sid, 60), sid))
            _send_twilio_audio(ws, STREAM, tone_ms=400, silence_ms=400)
            _, code = _drain_until_close(ws)
    assert code == 1000 and len(ended) == hang_ups
    assert tts.spoken_texts == ([dialog.GOODBYE_PROMPT] if hang_ups else [])


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "<Say>I'm sorry, I can't continue this call"),
        ({"transfer_number": PERSON}, f"<Dial>{PERSON}</Dial>"),
    ],
)
def test_the_webhook_says_what_happens_if_the_stream_ends(
    overrides: dict[str, Any], expected: str
) -> None:
    with TestClient(create_app(settings(**overrides), run_session=Sessions())) as client:
        params = call()
        body = client.post("/twilio/voice", data=params, headers=signed(params)).text
    assert body.index("</Connect>") < body.index(expected)


def test_the_webhook_refuses_calls_it_cannot_serve() -> None:
    app = create_app(settings(elevenlabs_api_key=None), run_session=Sessions())
    with TestClient(app) as client:
        params = call()
        body = client.post("/twilio/voice", data=params, headers=signed(params)).text
    assert "<Connect" not in body and "<Say>" in body


def test_transfers_need_a_valid_number_and_hang_up_credentials() -> None:
    with pytest.raises(ValueError, match="E.164"):
        settings(transfer_number="12345")
    with pytest.raises(ValueError, match="account SID"):
        settings(transfer_number=PERSON, twilio_account_sid="")


async def test_an_oversized_webhook_body_is_not_buffered() -> None:
    cfg = settings()
    app = create_app(cfg, run_session=Sessions())
    sent = 0

    async def chunks() -> Any:
        nonlocal sent
        for _ in range(1000):
            sent += 1
            yield b"x" * 4096

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://voice") as client:
            response = await client.post("/twilio/voice", content=chunks())
            declared = await client.post("/twilio/voice", content=b"x" * 20_000)
    assert response.status_code == declared.status_code == 413
    assert sent < 10


def test_a_non_ascii_token_is_refused_not_raised() -> None:
    expires = int(time.time()) + 30
    assert not TokenVerifier(SECRET, 60).verify(f"{expires}.é", "CA1")
    with TestClient(create_app(settings(), run_session=Sessions())) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(f"{expires}.é"))
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
    assert closed.value.code == 1008


async def test_speech_that_never_becomes_audible_is_reported_once() -> None:
    mute: list[bool] = []

    async def on_mute() -> None:
        mute.append(True)

    processor = EngineAnswerProcessor(object(), speech_timeout=0.2, on_mute=on_mute)  # type: ignore[arg-type]
    said = TTSSpeakFrame("Hello.")
    await run_test(processor, frames_to_send=[said, SleepFrame(sleep=0.5)])
    assert mute == [True]
    processor = EngineAnswerProcessor(object(), speech_timeout=0.2, on_mute=on_mute)  # type: ignore[arg-type]
    await run_test(
        processor, frames_to_send=[said, BotStartedSpeakingFrame(), SleepFrame(sleep=0.5)]
    )
    assert mute == [True]
