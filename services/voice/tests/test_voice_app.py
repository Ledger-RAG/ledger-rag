import asyncio
import base64
import json
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect
from twilio.request_validator import RequestValidator

from ledger_voice import app as app_module
from ledger_voice import engine as engine_module
from ledger_voice.app import StreamStart, VoiceRuntime, create_app, run_pipecat_session
from ledger_voice.config import VoiceSettings
from ledger_voice.engine import BUSY_PROMPT, FAILURE_PROMPT, EngineClient
from ledger_voice.simulate import mulaw_encode
from ledger_voice.tokens import TokenVerifier, mint

AUTH = "twilio-auth-token-for-tests"
SECRET = "stream-secret-" + "x" * 32
PUBLIC = "https://voice.example.test"
LINE = "+15550001111"


def settings(**overrides: Any) -> VoiceSettings:
    values: dict[str, Any] = {
        "engine_token": SecretStr("t"),
        "twilio_auth_token": SecretStr(AUTH),
        "twilio_account_sid": "AC" + "0" * 32,
        "stream_secret": SecretStr(SECRET),
        "public_url": PUBLIC,
        "allowed_numbers": [LINE],
        "elevenlabs_api_key": SecretStr("el-test-key"),
        "tts_voice_id": "voice",
        "greeting": "",
    }
    values.update(overrides)
    return VoiceSettings(**values)


class Sessions:
    def __init__(self) -> None:
        self.started: list[StreamStart] = []

    async def __call__(self, websocket: Any, start: StreamStart, runtime: VoiceRuntime) -> None:
        self.started.append(start)


def signed(params: dict[str, str]) -> dict[str, str]:
    signature = RequestValidator(AUTH).compute_signature(f"{PUBLIC}/twilio/voice", params)
    return {"X-Twilio-Signature": signature}


def call(**extra: str) -> dict[str, str]:
    return {"CallSid": "CA" + "1" * 32, "To": LINE, "From": "+15559998888", **extra}


def test_webhook_requires_a_valid_twilio_signature() -> None:
    with TestClient(create_app(settings(), run_session=Sessions())) as client:
        assert client.post("/twilio/voice", data=call()).status_code == 403
        forged = {"X-Twilio-Signature": "AAAA"}
        assert client.post("/twilio/voice", data=call(), headers=forged).status_code == 403
        tampered = signed(call())
        response = client.post("/twilio/voice", data=call(To="+15550002222"), headers=tampered)
        assert response.status_code == 403


def test_webhook_connects_allowed_lines_with_a_call_bound_token() -> None:
    with TestClient(create_app(settings(), run_session=Sessions())) as client:
        params = call()
        response = client.post("/twilio/voice", data=params, headers=signed(params))
        assert response.status_code == 200
        body = response.text
        assert '<Stream url="wss://voice.example.test/twilio/media">' in body
        token = body.split('name="token" value="')[1].split('"')[0]
        assert TokenVerifier(SECRET, 60).verify(token, params["CallSid"])


def test_webhook_rejects_lines_this_service_does_not_answer() -> None:
    with TestClient(create_app(settings(), run_session=Sessions())) as client:
        params = call(To="+15550009999")
        response = client.post("/twilio/voice", data=params, headers=signed(params))
        assert response.status_code == 200 and "<Reject" in response.text


def test_webhook_is_unavailable_without_twilio_configuration() -> None:
    app = create_app(settings(twilio_auth_token=None), run_session=Sessions())
    with TestClient(app) as client:
        assert client.post("/twilio/voice", data=call()).status_code == 503


def start_message(token: str, call_sid: str = "CA" + "2" * 32) -> str:
    return json.dumps(
        {
            "event": "start",
            "start": {
                "streamSid": "MZ" + "3" * 32,
                "callSid": call_sid,
                "accountSid": "AC" + "0" * 32,
                "customParameters": {"token": token},
            },
        }
    )


def test_media_stream_starts_only_with_a_valid_single_use_token() -> None:
    sessions = Sessions()
    call_sid = "CA" + "2" * 32
    with TestClient(create_app(settings(), run_session=sessions)) as client:
        token = mint(SECRET, call_sid, 60)
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(json.dumps({"event": "connected"}))
            ws.send_text(start_message(token, call_sid))
            with pytest.raises(WebSocketDisconnect):
                ws.receive_text()
        assert [s.call_sid for s in sessions.started] == [call_sid]
        # Replaying the same token for the same call is refused.
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(token, call_sid))
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 1008 and len(sessions.started) == 1


@pytest.mark.parametrize(
    "token",
    [mint(SECRET, "CA" + "9" * 32, 60), mint("other-secret" * 4, "CA" + "2" * 32, 60), "", "1.x"],
)
def test_media_stream_rejects_bad_tokens_before_any_media(token: str) -> None:
    sessions = Sessions()
    with TestClient(create_app(settings(), run_session=sessions)) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_text(start_message(token))
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 1008 and sessions.started == []


def test_browser_origin_websockets_are_refused() -> None:
    sessions = Sessions()
    with TestClient(create_app(settings(), run_session=sessions)) as client:
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(
                "/twilio/media", headers={"Origin": "https://evil.example"}
            ) as ws:
                ws.receive_text()
        assert closed.value.code == 1008 and sessions.started == []


def test_tokens_expire_and_bind_to_the_call() -> None:
    verifier = TokenVerifier(SECRET, 60)
    token = mint(SECRET, "CA1", 60, now=1000)
    assert not verifier.verify(token, "CA1", now=1061)  # expired
    assert not verifier.verify(token, "CA2", now=1001)  # other call
    assert verifier.verify(token, "CA1", now=1001)
    assert not verifier.verify(mint(SECRET, "CA3", 600, now=1000), "CA3", now=1000)  # ttl too long


def test_production_requires_https_and_twilio_material() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        VoiceSettings(environment="production", engine_url="http://engine", public_url=PUBLIC)
    with pytest.raises(ValueError, match="LEDGER_VOICE_TWILIO_AUTH_TOKEN"):
        VoiceSettings(environment="production", engine_url="https://engine.test", public_url=PUBLIC)
    with pytest.raises(ValueError, match="E.164"):
        settings(allowed_numbers=["5550001111"])


def test_voice_variables_do_not_collide_with_engine_settings() -> None:
    from ledger_rag.core.config import Settings

    engine_fields = set(Settings.model_fields)
    for name in VoiceSettings.model_fields:
        assert f"voice_{name}" not in engine_fields, name


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [
        ("", []),
        ("+15550001111", [LINE]),
        ("+15550001111, +15550002222", [LINE, "+15550002222"]),
        ('["+15550001111"]', [LINE]),
    ],
)
def test_allowed_numbers_parse_from_the_environment(
    raw: str, parsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEDGER_VOICE_ALLOWED_NUMBERS", raw)
    assert VoiceSettings().allowed_numbers == parsed


def test_binary_frame_before_start_is_refused_cleanly() -> None:
    # Twilio speaks JSON text frames; an unauthenticated binary frame must close with
    # 1008, not raise out of the ASGI app.
    sessions = Sessions()
    with TestClient(create_app(settings(), run_session=sessions)) as client:
        with client.websocket_connect("/twilio/media") as ws:
            ws.send_bytes(b"\x00\x01")
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 1008 and sessions.started == []


# --- Gate 2 & Gate 3: bounds, engine failure parity, barge-in --------------------------


class FakeSTT(FrameProcessor):
    """Drives turn start/stop from inbound audio energy so tests exercise real media."""

    def __init__(self, transcript: str = "What was revenue in 2024?") -> None:
        super().__init__()
        self._transcript = transcript
        self._speaking = False
        self._silence = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            peak = int(np.max(np.abs(samples))) if len(samples) else 0
            if peak > 1000:
                self._silence = 0
                if not self._speaking:
                    self._speaking = True
                    await self.push_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
                    await self.push_frame(
                        TranscriptionFrame(
                            text=self._transcript,
                            user_id="caller",
                            timestamp="t",
                            finalized=True,
                        )
                    )
            elif self._speaking:
                self._silence += 1
                if self._silence >= 10:
                    self._speaking = False
                    await self.push_frame(
                        VADUserStoppedSpeakingFrame(stop_secs=VADParams().stop_secs)
                    )
        await self.push_frame(frame, direction)


class FakeTTS(TTSService):
    """Records every text sent to TTS and emits 8 kHz audio without live ElevenLabs."""

    def __init__(self, *, chunks: int = 2, chunk_delay: float = 0.0) -> None:
        super().__init__(
            settings=TTSSettings(model=None, voice=None, language=None),
            push_text_frames=False,
            push_stop_frames=True,
            push_start_frame=True,
            pause_frame_processing=True,
            sample_rate=8000,
        )
        self._chunks = chunks
        self._chunk_delay = chunk_delay
        self.spoken_texts: list[str] = []
        self.cancelled = False
        self.interrupted_contexts: list[str] = []

    async def on_audio_context_interrupted(self, context_id: str) -> None:
        self.interrupted_contexts.append(context_id)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        self.spoken_texts.append(text)
        pcm = (np.sin(np.linspace(0, 20, 160)) * 8000).astype(np.int16).tobytes()
        try:
            for _ in range(self._chunks):
                yield TTSAudioRawFrame(
                    audio=pcm, sample_rate=8000, num_channels=1, context_id=context_id
                )
                if self._chunk_delay:
                    await asyncio.sleep(self._chunk_delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def _send_twilio_audio(ws: Any, stream_sid: str, *, tone_ms: int, silence_ms: int) -> None:
    def send_pcm(pcm: np.ndarray) -> None:
        encoded = mulaw_encode(pcm)
        for index in range(0, len(encoded), 160):
            ws.send_text(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": stream_sid,
                        "media": {
                            "track": "inbound",
                            "payload": base64.b64encode(encoded[index : index + 160]).decode(),
                        },
                    }
                )
            )

    if tone_ms:
        samples = np.arange(8000 * tone_ms // 1000)
        tone = (np.sin(2 * np.pi * 200 * samples / 8000) * 10000).astype(np.int16)
        send_pcm(tone)
    if silence_ms:
        send_pcm(np.zeros(8000 * silence_ms // 1000, dtype=np.int16))


_PORTAL_TASK = "anyio.from_thread.BlockingPortal."


class _CallsFinished:
    """Counts finished calls; each ``wait`` consumes one, so a later call never sees
    an earlier call's completion."""

    def __init__(self) -> None:
        self._done = threading.Semaphore(0)

    def set(self) -> None:
        self._done.release()

    def wait(self, timeout: float) -> bool:
        return self._done.acquire(timeout=timeout)


def _tracked_session() -> tuple[
    Callable[[Any, StreamStart, VoiceRuntime], Any],
    list[list[str]],
    _CallsFinished,
]:
    """Wrap ``run_pipecat_session`` to record any tasks left running after a call."""
    leaked: list[list[str]] = []
    finished = _CallsFinished()

    async def runner(ws: Any, start: StreamStart, runtime: VoiceRuntime) -> None:
        before = set(asyncio.all_tasks())
        try:
            await run_pipecat_session(ws, start, runtime)
        finally:
            await asyncio.sleep(0)
            after = {
                task.get_name()
                for task in asyncio.all_tasks() - before
                # TestClient's own calls from the client thread run as portal tasks.
                if not task.done() and not task.get_name().startswith(_PORTAL_TASK)
            }
            leaked.append(sorted(after))
            finished.set()

    return runner, leaked, finished


@contextmanager
def media_stream(client: TestClient) -> Iterator[Any]:
    """A Twilio media stream that is left only once the service has finished the call.

    Leaving earlier makes the test client cancel the call's task, and a cancellation that
    lands while Pipecat stops its own tasks comes back as an unrelated ``CancelledError``.
    """
    with client.websocket_connect("/twilio/media") as ws:
        yield ws
        ws.close(1000)
        runtime: VoiceRuntime = client.app.state.runtime  # type: ignore[attr-defined]
        deadline = time.monotonic() + 10.0
        while runtime.sessions._value < runtime.settings.max_calls:
            assert time.monotonic() < deadline, "the call did not end"
            time.sleep(0.005)


def _drain_until_close(ws: Any) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    while True:
        try:
            events.append(json.loads(ws.receive_text()))
        except WebSocketDisconnect as closed:
            return events, closed.code


def test_capacity_exhausted_closes_with_1013() -> None:
    entered = threading.Event()
    release = threading.Event()
    started: list[str] = []

    async def hold_call(ws: Any, start: StreamStart, runtime: VoiceRuntime) -> None:
        started.append(start.call_sid)
        entered.set()
        await asyncio.to_thread(release.wait, 5.0)

    app = create_app(settings(max_calls=1), run_session=hold_call)
    with TestClient(app) as client:
        call1 = "CA" + "a" * 32
        call2 = "CA" + "b" * 32
        call3 = "CA" + "c" * 32
        with client.websocket_connect("/twilio/media") as ws1:
            ws1.send_text(start_message(mint(SECRET, call1, 60), call1))
            assert entered.wait(timeout=2.0)
            with client.websocket_connect("/twilio/media") as ws2:
                ws2.send_text(start_message(mint(SECRET, call2, 60), call2))
                with pytest.raises(WebSocketDisconnect) as closed:
                    ws2.receive_text()
            assert closed.value.code == 1013
            assert started == [call1]
            release.set()
        # Capacity is freed once call 1 ends, so a new call is admitted.
        with client.websocket_connect("/twilio/media") as ws3:
            ws3.send_text(start_message(mint(SECRET, call3, 60), call3))
            with pytest.raises(WebSocketDisconnect):
                ws3.receive_text()
        assert started == [call1, call3]


def test_oversized_messages_over_max_message_bytes_are_refused() -> None:
    # Pre-start oversized message closes with 1008 before starting a session.
    sessions = Sessions()
    cfg = settings(max_message_bytes=1024)
    with TestClient(create_app(cfg, run_session=sessions)) as client:
        with media_stream(client) as ws:
            ws.send_text("{" + " " * 2048 + "}")
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 1008 and sessions.started == []

    # Mid-session oversized message closes with 1009 and leaves no leaked tasks.
    runner, leaked, finished = _tracked_session()
    engine = EngineClient(
        cfg, httpx.MockTransport(lambda _req: httpx.Response(200, json={"answer": "ok"}))
    )
    app = create_app(
        cfg,
        run_session=runner,
        engine=engine,
        make_speech=lambda _s: (FakeSTT(), FakeTTS()),
    )
    call_sid = "CA" + "4" * 32
    with TestClient(app) as client:
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
            ws.send_text(json.dumps({"event": "media", "pad": "x" * 2048}))
            _, close_code = _drain_until_close(ws)
            assert close_code == 1009
            assert finished.wait(timeout=2.0)
    assert leaked == [[]]


def test_call_duration_limit_ends_session_with_normal_close() -> None:
    cfg = VoiceSettings.model_construct(
        **{**settings(max_calls=1, twilio_account_sid="").model_dump(), "max_call_seconds": 1}
    )
    runner, leaked, finished = _tracked_session()
    engine = EngineClient(
        cfg, httpx.MockTransport(lambda _req: httpx.Response(200, json={"answer": "ok"}))
    )
    app = create_app(
        cfg,
        run_session=runner,
        engine=engine,
        make_speech=lambda _s: (FakeSTT(), FakeTTS()),
    )
    with TestClient(app) as client:
        for suffix in ("5", "6"):
            call_sid = "CA" + suffix * 32
            with media_stream(client) as ws:
                ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
                _, close_code = _drain_until_close(ws)
                assert close_code == 1000
                assert finished.wait(timeout=2.0)
    assert leaked == [[], []]


@pytest.mark.parametrize("status_code", [401, 403])
def test_engine_auth_errors_log_and_close_1008_without_speaking(
    status_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[tuple[str, dict[str, Any]]] = []

    class SpyLogger:
        def error(self, event: str, **fields: Any) -> None:
            logged.append((event, fields))

    monkeypatch.setattr(engine_module, "logger", SpyLogger())
    tts = FakeTTS()
    cfg = settings(twilio_account_sid="")
    engine = EngineClient(
        cfg,
        httpx.MockTransport(
            lambda req: httpx.Response(
                200 if req.method == "GET" else status_code, text="secret auth failure payload"
            )
        ),
    )
    runner, leaked, finished = _tracked_session()
    app = create_app(
        cfg, run_session=runner, engine=engine, make_speech=lambda _s: (FakeSTT(), tts)
    )
    call_sid = "CA" + "7" * 32
    with TestClient(app) as client:
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
            _send_twilio_audio(ws, "MZ" + "3" * 32, tone_ms=400, silence_ms=400)
            events, close_code = _drain_until_close(ws)
            assert close_code == 1008
            assert finished.wait(timeout=2.0)
    assert not any(event["event"] == "media" for event in events)
    assert tts.spoken_texts == []
    assert logged == [("voice_engine_auth_failed", {"status_code": status_code})]
    assert leaked == [[]]


@pytest.mark.parametrize(
    ("failure", "expected_prompt"),
    [
        (httpx.Response(429, text="secret quota detail"), BUSY_PROMPT),
        (httpx.Response(500, text="secret audit-log outage detail"), FAILURE_PROMPT),
        (httpx.ReadTimeout("secret timeout detail"), FAILURE_PROMPT),
        (httpx.ConnectError("secret connect detail"), FAILURE_PROMPT),
    ],
)
def test_repeated_engine_failures_speak_fixed_phrase_then_close_1013(
    failure: httpx.Response | Exception, expected_prompt: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200)
        if isinstance(failure, Exception):
            raise failure
        return failure

    tts = FakeTTS(chunks=2)
    cfg = settings(twilio_account_sid="", max_engine_failures=1)
    engine = EngineClient(cfg, httpx.MockTransport(handler))
    runner, leaked, finished = _tracked_session()
    app = create_app(
        cfg, run_session=runner, engine=engine, make_speech=lambda _s: (FakeSTT(), tts)
    )
    call_sid = "CA" + "8" * 32
    with TestClient(app) as client:
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
            _send_twilio_audio(ws, "MZ" + "3" * 32, tone_ms=400, silence_ms=400)
            events, close_code = _drain_until_close(ws)
            assert close_code == 1013
            assert finished.wait(timeout=2.0)
    assert tts.spoken_texts == [expected_prompt]
    assert all("secret" not in spoken for spoken in tts.spoken_texts)
    assert any(event["event"] == "media" for event in events)
    assert leaked == [[]]


def test_barge_in_during_playback_sends_clear_cancels_tts_and_keeps_capacity() -> None:
    cfg = settings(max_calls=1, twilio_account_sid="")
    tts_first = FakeTTS(chunks=40, chunk_delay=0.05)
    tts_second = FakeTTS(chunks=2)
    tts_queue = iter([tts_first, tts_second])
    runner, leaked, finished = _tracked_session()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer": "Revenue was 120 million in 2024.",
                "abstained": False,
                "profile": "voice",
                "request_id": "r1",
            },
        )

    engine = EngineClient(cfg, httpx.MockTransport(handler))
    app = create_app(
        cfg,
        run_session=runner,
        engine=engine,
        make_speech=lambda _s: (FakeSTT(), next(tts_queue)),
    )
    stream_sid = "MZ" + "3" * 32
    with TestClient(app) as client:
        call1 = "CA" + "a" * 32
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call1, 60), call1))
            _send_twilio_audio(ws, stream_sid, tone_ms=400, silence_ms=400)
            # Wait until playback media from the answer starts arriving.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = json.loads(ws.receive_text())
                if msg["event"] == "media":
                    break
            else:
                raise AssertionError("playback media never arrived")
            # Caller interrupts during playback.
            _send_twilio_audio(ws, stream_sid, tone_ms=100, silence_ms=0)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = json.loads(ws.receive_text())
                if msg["event"] == "clear":
                    assert msg == {"event": "clear", "streamSid": stream_sid}
                    break
            else:
                raise AssertionError("barge-in clear never arrived")
            ws.close(1000)
            assert finished.wait(timeout=2.0)
        assert tts_first.cancelled or bool(tts_first.interrupted_contexts)

        # Capacity must be restored so a second call (max_calls=1) is admitted.
        call2 = "CA" + "b" * 32
        with media_stream(client) as ws2:
            ws2.send_text(start_message(mint(SECRET, call2, 60), call2))
            _send_twilio_audio(ws2, stream_sid, tone_ms=400, silence_ms=400)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = json.loads(ws2.receive_text())
                if msg["event"] == "media":
                    break
            else:
                raise AssertionError("second call playback media never arrived")
            ws2.close(1000)
            assert finished.wait(timeout=2.0)
    assert tts_second.spoken_texts == ["Revenue was 120 million in 2024."]
    assert leaked == [[], []]


def test_barge_in_cancels_in_flight_engine_call_and_sends_clear() -> None:
    cfg = settings(max_calls=1, twilio_account_sid="")
    engine_started = threading.Event()
    engine_cancelled = threading.Event()
    tts = FakeTTS(chunks=2)
    runner, leaked, finished = _tracked_session()

    class BlockingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200)
            engine_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                engine_cancelled.set()
                raise
            return httpx.Response(200, json={"answer": "unreachable"})

    engine = EngineClient(cfg, BlockingTransport())
    app = create_app(
        cfg,
        run_session=runner,
        engine=engine,
        make_speech=lambda _s: (FakeSTT(), tts),
    )
    stream_sid = "MZ" + "3" * 32
    with TestClient(app) as client:
        call1 = "CA" + "c" * 32
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call1, 60), call1))
            _send_twilio_audio(ws, stream_sid, tone_ms=400, silence_ms=400)
            assert engine_started.wait(timeout=3.0)
            # A second question replaces the call in flight once its turn ends.
            _send_twilio_audio(ws, stream_sid, tone_ms=100, silence_ms=400)
            assert engine_cancelled.wait(timeout=2.0)
            ws.close(1000)
            assert finished.wait(timeout=2.0)
        assert tts.spoken_texts == []

        # Capacity must be restored after barge-in.
        call2 = "CA" + "d" * 32
        with media_stream(client) as ws2:
            ws2.send_text(start_message(mint(SECRET, call2, 60), call2))
            ws2.close(1000)
            assert finished.wait(timeout=2.0)
    assert leaked == [[], []]


def test_answered_turn_logs_per_stage_latency_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: list[tuple[str, dict[str, Any]]] = []

    class SpyLogger:
        def info(self, event: str, **fields: Any) -> None:
            logged.append((event, fields))

        warning = error = info

    monkeypatch.setattr(app_module, "logger", SpyLogger())
    cfg = settings(twilio_account_sid="")
    answer = "Revenue was 120 million in 2024."
    engine = EngineClient(
        cfg,
        httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"answer": answer, "abstained": False, "profile": "voice", "request_id": "r"},
            )
        ),
    )
    runner, leaked, finished = _tracked_session()
    app = create_app(
        cfg, run_session=runner, engine=engine, make_speech=lambda _s: (FakeSTT(), FakeTTS())
    )
    call_sid = "CA" + "9" * 32
    with TestClient(app) as client:
        with media_stream(client) as ws:
            ws.send_text(start_message(mint(SECRET, call_sid, 60), call_sid))
            _send_twilio_audio(ws, "MZ" + "3" * 32, tone_ms=400, silence_ms=400)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if json.loads(ws.receive_text())["event"] == "media":
                    break
            else:
                raise AssertionError("reply media never arrived")
            ws.close(1000)
            assert finished.wait(timeout=2.0)

    turns = [fields for event, fields in logged if event == "voice_turn_latency"]
    assert len(turns) == 1
    turn = turns[0]
    assert turn["call"] == call_sid[-6:]
    assert turn["turn"] == 1
    assert turn["outcome"] == "answered"
    for stage in ("turn_commit_ms", "engine_ms", "tts_first_byte_ms", "transport_ms"):
        assert isinstance(turn[stage], float) and turn[stage] >= 0, stage
    assert turn["vad_stop_ms"] == VADParams().stop_secs * 1000
    assert turn["server_ms"] >= turn["engine_ms"]
    assert set(turn) == {
        "call",
        "turn",
        "outcome",
        "vad_stop_ms",
        "turn_commit_ms",
        "engine_ms",
        "tts_first_byte_ms",
        "transport_ms",
        "server_ms",
        "filler",
        "first_sound_ms",
    }
    assert turn["filler"] is False and turn["first_sound_ms"] is None
    summaries = [fields for event, fields in logged if event == "voice_call_latency"]
    assert len(summaries) == 1
    assert summaries[0]["turns"] == 1
    assert json.loads(summaries[0]["stages"])["transport_ms"]["n"] == 1
    assert answer not in repr(logged)
    assert leaked == [[]]
