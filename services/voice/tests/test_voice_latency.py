import io
import json
from pathlib import Path

import pytest

from ledger_voice.latency import (
    SIMULATOR_STAGE,
    STAGES,
    TurnLatency,
    main,
    parse_lines,
    percentile,
)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1000


def _speak(latency: TurnLatency, context: str = "c", text: str = "reply") -> None:
    """What the probe and the socket wrapper report for one spoken text."""
    latency.speech_announced(text, context)
    if mark := latency.tts_audio(context):
        latency.audio_marked(mark)


def _answered_turn(latency: TurnLatency, clock: Clock) -> None:
    latency.speech_ended(stop_secs=0.2)
    clock.advance(30)
    latency.turn_committed()
    clock.advance(800)
    latency.engine_replied(engine_ms=795.04, outcome="answered")
    latency.speech_requested("reply")
    clock.advance(150)
    _speak(latency)
    clock.advance(20)
    latency.audio_sent()


def test_answered_turn_emits_every_stage_once() -> None:
    clock = Clock()
    emitted: list[dict[str, object]] = []
    latency = TurnLatency(emit=emitted.append, clock=clock)

    _answered_turn(latency, clock)
    # Later audio of the same reply must not emit a second record.
    _speak(latency)
    clock.advance(20)
    latency.audio_sent()

    assert emitted == [
        {
            "outcome": "answered",
            "vad_stop_ms": 200.0,
            "turn_commit_ms": 30.0,
            "engine_ms": 795.0,
            "tts_first_byte_ms": 150.0,
            "transport_ms": 20.0,
            "server_ms": 1200.0,
            "filler": False,
            "first_sound_ms": None,
        }
    ]
    assert not latency.awaiting_audio_send


def test_interrupted_or_silent_turns_log_nothing() -> None:
    clock = Clock()
    emitted: list[dict[str, object]] = []
    latency = TurnLatency(emit=emitted.append, clock=clock)

    # Barge-in before any audio: the turn is dropped.
    latency.speech_ended(stop_secs=0.2)
    latency.turn_committed()
    latency.engine_replied(engine_ms=500, outcome="answered")
    latency.speech_requested("reply")
    latency.reset()
    _speak(latency)
    latency.audio_sent()
    # Media written before any reply audio (or for an empty reply) is not a sample.
    latency.speech_ended(stop_secs=0.2)
    latency.turn_committed()
    latency.engine_replied(engine_ms=500, outcome="abstained")
    latency.audio_sent()

    assert emitted == []
    assert latency.records == []


def test_speech_end_is_the_last_vad_stop_before_the_commit() -> None:
    clock = Clock()
    emitted: list[dict[str, object]] = []
    latency = TurnLatency(emit=emitted.append, clock=clock)

    latency.speech_ended(stop_secs=0.2)  # a pause mid-question
    clock.advance(400)
    _answered_turn(latency, clock)
    assert emitted[0]["turn_commit_ms"] == 30.0


def test_missing_vad_mark_leaves_its_stages_empty() -> None:
    clock = Clock()
    emitted: list[dict[str, object]] = []
    latency = TurnLatency(emit=emitted.append, clock=clock)

    latency.turn_committed()
    latency.engine_replied(engine_ms=10, outcome="answered")
    latency.speech_requested("reply")
    _speak(latency)
    latency.audio_sent()

    record = emitted[0]
    assert record["vad_stop_ms"] is None
    assert record["turn_commit_ms"] is None
    assert record["server_ms"] is None
    assert record["tts_first_byte_ms"] == 0.0


def test_call_summary_counts_samples_per_stage() -> None:
    clock = Clock()
    latency = TurnLatency(emit=lambda _r: None, clock=clock)
    for _ in range(3):
        _answered_turn(latency, clock)

    summary = latency.call_summary()
    assert set(summary) == set(STAGES)
    assert summary["engine_ms"] == {"n": 3, "p50": 795.0, "p95": 795.0}
    assert len(latency.records) == 3


def test_call_summary_leaves_out_failed_turns() -> None:
    clock = Clock()
    latency = TurnLatency(emit=lambda _r: None, clock=clock)
    _answered_turn(latency, clock)
    latency.speech_ended(stop_secs=0.2)
    latency.turn_committed()
    latency.engine_replied(engine_ms=8000, outcome="failed")
    latency.speech_requested("reply")
    _speak(latency)
    latency.audio_sent()

    assert len(latency.records) == 2
    assert latency.call_summary()["engine_ms"] == {"n": 1, "p50": 795.0, "p95": 795.0}


@pytest.mark.parametrize(
    ("values", "p50", "p95"),
    [
        ([], None, None),
        ([5.0], 5.0, 5.0),
        ([3.0, 1.0, 2.0, 4.0], 2.0, 4.0),
        ([float(v) for v in range(1, 21)], 10.0, 19.0),
    ],
)
def test_percentile_is_nearest_rank(values: list[float], p50: float, p95: float) -> None:
    assert percentile(values, 0.50) == p50
    assert percentile(values, 0.95) == p95


CONSOLE_LINES = [
    # structlog's default console format, with colour codes as on a terminal.
    "2026-12-03 10:00:01 [\x1b[32minfo     \x1b[0m] \x1b[1mvoice_turn_latency\x1b[0m "
    "\x1b[36mcall\x1b[0m=abc123 \x1b[36mengine_ms\x1b[0m=800.0 \x1b[36moutcome\x1b[0m=answered "
    "\x1b[36mserver_ms\x1b[0m=1200.5 \x1b[36mtransport_ms\x1b[0m=20.0 "
    "\x1b[36mtts_first_byte_ms\x1b[0m=150.0 \x1b[36mturn\x1b[0m=1 "
    "\x1b[36mturn_commit_ms\x1b[0m=30.0 \x1b[36mvad_stop_ms\x1b[0m=200.0",
    "2026-12-03 10:00:09 [info     ] voice_turn_latency call=abc123 engine_ms=600.0 "
    "outcome=abstained server_ms=None transport_ms=10.0 tts_first_byte_ms=140.0 turn=2 "
    "turn_commit_ms=None vad_stop_ms=None",
    # Ignored: the per-turn engine line and the per-call summary.
    "2026-12-03 10:00:09 [info     ] voice_turn call=abc123 engine_ms=999.0 turn=2",
    '2026-12-03 10:00:30 [info     ] voice_call_latency call=abc123 stages={"engine_ms":{"n":2}}',
    # JSON-rendered events also parse.
    '{"event": "voice_turn_latency", "outcome": "too_long", "engine_ms": 700.0, '
    '"server_ms": 1100.0, "transport_ms": null}',
    # A failure prompt after an engine timeout: left out unless --all-outcomes.
    "2026-12-03 10:01:00 [info     ] voice_turn_latency call=abc123 engine_ms=8000.0 "
    "outcome=failed server_ms=8400.0 transport_ms=5.0 tts_first_byte_ms=150.0 turn=3 "
    "turn_commit_ms=30.0 vad_stop_ms=200.0",
]
SIMULATOR_OUTPUT = [
    "{",
    '  "end_of_audio_to_first_reply_ms": 1500.2,',
    '  "reply_seconds": 2.1,',
    '  "clear_events": 0,',
    '  "server_closed_early_with": null',
    "}",
    "reply audio: /tmp/reply.wav",
    '{"end_of_audio_to_first_reply_ms": null, "reply_seconds": 0}',
    '{"end_of_audio_to_first_reply_ms": 1300}',
]


def test_parser_reads_console_json_and_simulator_lines() -> None:
    samples = parse_lines([*CONSOLE_LINES, *SIMULATOR_OUTPUT])
    assert samples["engine_ms"] == [800.0, 600.0, 700.0]
    assert samples["server_ms"] == [1200.5, 1100.0]
    assert samples["transport_ms"] == [20.0, 10.0]
    assert samples["turn_commit_ms"] == [30.0]
    assert samples["tts_first_byte_ms"] == [150.0, 140.0]
    assert samples[SIMULATOR_STAGE] == [1500.2, 1300.0]


def test_cli_summarizes_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    logs = tmp_path / "service.log"
    logs.write_text("\n".join(CONSOLE_LINES))
    sim = tmp_path / "gate5-sim.log"
    sim.write_text("\n".join(SIMULATOR_OUTPUT))

    main([str(logs), str(sim)])

    summary = json.loads(capsys.readouterr().out)
    assert summary["engine_ms"] == {"n": 3, "p50": 700.0, "p95": 800.0}
    assert summary[SIMULATOR_STAGE] == {"n": 2, "p50": 1300.0, "p95": 1500.2}
    assert summary["vad_stop_ms"] == {"n": 1, "p50": 200.0, "p95": 200.0}


def test_cli_reads_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(SIMULATOR_OUTPUT)))
    main([])
    summary = json.loads(capsys.readouterr().out)
    assert summary[SIMULATOR_STAGE]["n"] == 2
    assert summary["engine_ms"] == {"n": 0, "p50": None, "p95": None}


def test_failed_and_busy_turns_count_only_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert parse_lines(CONSOLE_LINES, outcomes=None)["engine_ms"] == [800.0, 600.0, 700.0, 8000.0]
    logs = tmp_path / "service.log"
    logs.write_text("\n".join(CONSOLE_LINES))
    main(["--all-outcomes", str(logs)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["engine_ms"] == {"n": 4, "p50": 700.0, "p95": 8000.0}


def test_noise_while_the_engine_works_keeps_the_turn_being_timed() -> None:
    now = [0.0]
    records: list[dict[str, object]] = []
    latency = TurnLatency(emit=records.append, clock=lambda: now[0])
    latency.speech_ended(0.2)
    latency.turn_committed()
    now[0] = 1.0
    latency.speech_ended(0.2)  # a cough
    latency.engine_replied(900.0, "answered")
    latency.speech_requested("reply")
    _speak(latency)
    latency.audio_sent()
    assert records[0]["server_ms"] == 1200.0


def test_filler_audio_is_timed_apart_from_the_reply() -> None:
    clock = Clock()
    latency = TurnLatency(emit=lambda _r: None, clock=clock)
    latency.speech_ended(stop_secs=0.2)
    latency.turn_committed()
    clock.advance(500)
    latency.filler_requested("One moment.")
    _speak(latency, "f", "One moment.")
    latency.audio_sent()
    clock.advance(300)
    latency.engine_replied(800, "answered")
    latency.speech_requested("reply")
    latency.audio_sent()  # more filler media: not the reply
    clock.advance(100)
    _speak(latency)
    latency.audio_sent()

    (record,) = latency.records
    assert record["filler"] is True
    assert record["first_sound_ms"] == 700.0
    assert record["tts_first_byte_ms"] == 100.0
    assert record["server_ms"] == 1100.0


def test_unidentified_reply_audio_leaves_its_stages_empty() -> None:
    latency = TurnLatency(emit=lambda _r: None, clock=Clock())
    latency.speech_ended(stop_secs=0.2)
    latency.turn_committed()
    latency.engine_replied(10, "answered")
    latency.speech_requested("reply")
    assert latency.tts_audio(None) is None  # audio that names no context
    latency.audio_sent()
    assert latency.records == []
    latency.flush()

    (record,) = latency.records
    assert record["engine_ms"] == 10
    assert [record[k] for k in ("tts_first_byte_ms", "transport_ms", "server_ms")] == [None] * 3


def test_a_mark_from_a_dropped_turn_is_ignored() -> None:
    latency = TurnLatency(emit=lambda _r: None, clock=Clock())
    latency.turn_committed()
    latency.engine_replied(10, "answered")
    latency.speech_requested("reply")
    latency.speech_announced("reply", "old")
    stale = latency.tts_audio("old")
    latency.turn_committed()
    assert stale is not None
    latency.audio_marked(stale)
    assert not latency.awaiting_audio_send
