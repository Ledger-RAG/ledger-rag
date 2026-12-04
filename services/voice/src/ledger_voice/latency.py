"""Per-stage reply latency for ADR 0006 gate 5, and a parser that summarizes it.

The service marks each turn with a spoken reply at five points on one monotonic clock:

1. the VAD decides the caller stopped speaking (after ``stop_secs`` of silence);
2. the answer step commits the turn;
3. the engine replies (``engine_ms`` comes from the engine client);
4. TTS produces its first audio for the reply;
5. the transport writes the first reply ``media`` message to the WebSocket.

From these it logs one ``voice_turn_latency`` event per turn with a spoken reply,
including the fixed busy and failure prompts (see ``outcome``), with numbers only
(no transcript or answer text):

* ``vad_stop_ms``: the silence the VAD waited before deciding (its ``stop_secs``);
* ``turn_commit_ms``: VAD decision -> turn committed;
* ``engine_ms``: the engine round trip;
* ``tts_first_byte_ms``: speech requested -> first TTS audio;
* ``transport_ms``: first TTS audio -> first reply media written to the socket;
* ``server_ms``: caller's estimated end of speech (VAD decision minus ``stop_secs``)
  -> first reply media written. Network time to and from the caller is not in it;
  the simulator's ``end_of_audio_to_first_reply_ms`` includes it.

A turn that is interrupted, or that produces no audio, logs nothing. The service also
logs one ``voice_call_latency`` event per call with the sample count, p50 and p95 per
stage. ``ledger-voice-latency`` summarizes saved service logs and simulator output
across calls; by default it leaves out ``busy`` and ``failed`` turns, whose engine
time is a rejection or a client timeout rather than an answer.
"""

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

STAGES = (
    "vad_stop_ms",
    "turn_commit_ms",
    "engine_ms",
    "tts_first_byte_ms",
    "transport_ms",
    "server_ms",
)
SIMULATOR_STAGE = "end_of_audio_to_first_reply_ms"
# Turns whose engine time measures an answer; busy and failed turns speak a fixed prompt
# after a rejection or a client timeout.
ANSWER_OUTCOMES = frozenset({"answered", "abstained", "too_long"})

Fields = dict[str, float | int | str | None]


def _ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return round((end - start) * 1000, 1)


@dataclass
class _Turn:
    speech_end: float | None = None  # monotonic time of the VAD decision
    stop_secs: float = 0.0
    committed: float | None = None
    engine_ms: float | None = None
    outcome: str | None = None
    requested: float | None = None
    first_tts_audio: float | None = None


@dataclass
class TurnLatency:
    """Collects the marks for the current turn and emits one record per answered turn.

    Every mark is tolerant: a mark out of order is ignored rather than raising,
    because a latency probe must never fail a call.
    """

    emit: Callable[[Fields], None]
    clock: Callable[[], float] = time.monotonic
    records: list[Fields] = field(default_factory=list)
    _turn: _Turn = field(default_factory=_Turn)

    def reset(self) -> None:
        """A new caller turn or an interruption: drop the unfinished turn."""
        self._turn = _Turn()

    def speech_ended(self, stop_secs: float) -> None:
        # The latest VAD stop before the turn commits is the end of the turn's speech.
        if self._turn.committed is None:
            self._turn.speech_end = self.clock()
            self._turn.stop_secs = max(0.0, stop_secs)

    def turn_committed(self) -> None:
        if self._turn.committed is None:
            self._turn.committed = self.clock()

    def engine_replied(self, engine_ms: float, outcome: str) -> None:
        if self._turn.committed is not None and self._turn.engine_ms is None:
            self._turn.engine_ms = round(engine_ms, 1)
            self._turn.outcome = outcome

    def speech_requested(self) -> None:
        if self._turn.engine_ms is not None and self._turn.requested is None:
            self._turn.requested = self.clock()

    @property
    def awaiting_audio_send(self) -> bool:
        return self._turn.first_tts_audio is not None

    def tts_audio(self) -> None:
        # Attribution relies on every turn start interrupting (and so flushing) the
        # previous reply's queued audio, as Pipecat does while interruptions are on.
        # Without that, old queued media could be taken as this reply's first send.
        if self._turn.requested is not None and self._turn.first_tts_audio is None:
            self._turn.first_tts_audio = self.clock()

    def audio_sent(self) -> None:
        turn = self._turn
        if turn.first_tts_audio is None:
            return
        sent = self.clock()
        speech_end = None if turn.speech_end is None else turn.speech_end - turn.stop_secs
        record: Fields = {
            "outcome": turn.outcome,
            "vad_stop_ms": None if turn.speech_end is None else round(turn.stop_secs * 1000, 1),
            "turn_commit_ms": _ms(turn.speech_end, turn.committed),
            "engine_ms": turn.engine_ms,
            "tts_first_byte_ms": _ms(turn.requested, turn.first_tts_audio),
            "transport_ms": _ms(turn.first_tts_audio, sent),
            "server_ms": _ms(speech_end, sent),
        }
        self.records.append(record)
        self.reset()
        self.emit(record)

    def call_summary(self) -> dict[str, object]:
        """n, p50 and p95 per stage over this call's answer turns (as the CLI counts)."""
        answers = [r for r in self.records if r.get("outcome") in ANSWER_OUTCOMES]
        return summarize({stage: _values(answers, stage) for stage in STAGES})


def _values(records: Iterable[Mapping[str, object]], stage: str) -> list[float]:
    return [float(v) for r in records if isinstance(v := r.get(stage), int | float)]


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least ``fraction`` at or below."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(fraction * len(ordered))) - 1]


def summarize(samples: Mapping[str, list[float]]) -> dict[str, object]:
    return {
        stage: {"n": len(v), "p50": percentile(v, 0.50), "p95": percentile(v, 0.95)}
        for stage, v in samples.items()
    }


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PAIR = re.compile(r"(\w+)=(\S+)")
_SIMULATED = re.compile(rf'"{SIMULATOR_STAGE}":\s*(-?\d+(?:\.\d+)?|null)')


def parse_lines(
    lines: Iterable[str], outcomes: frozenset[str] | None = ANSWER_OUTCOMES
) -> dict[str, list[float]]:
    """Collect stage samples from service log lines and simulator output.

    Reads ``voice_turn_latency`` events (structlog's ``key=value`` console format or
    JSON) whose ``outcome`` is in ``outcomes`` (``None`` keeps every outcome), and the
    simulator's ``end_of_audio_to_first_reply_ms`` field. Everything else, including
    ``voice_call_latency`` summaries, is ignored.
    """
    samples: dict[str, list[float]] = {stage: [] for stage in (*STAGES, SIMULATOR_STAGE)}
    for raw in lines:
        line = _ANSI.sub("", raw)
        if simulated := _SIMULATED.search(line):
            if simulated.group(1) != "null":
                samples[SIMULATOR_STAGE].append(float(simulated.group(1)))
            continue
        if "voice_turn_latency" not in line:
            continue
        pairs: Mapping[str, object] = _json_fields(line) or dict(_PAIR.findall(line))
        if outcomes is not None and pairs.get("outcome") not in outcomes:
            continue
        for stage in STAGES:
            value = pairs.get(stage)
            if isinstance(value, bool) or not isinstance(value, int | float | str):
                continue  # missing or None for this turn
            try:
                samples[stage].append(float(value))
            except ValueError:
                continue
    return samples


def _json_fields(line: str) -> dict[str, object] | None:
    start = line.find("{")
    if start < 0:
        return None
    try:
        parsed = json.loads(line[start:])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ledger-voice-latency",
        description="Summarize voice reply latency (p50, p95, n) from service logs "
        "and simulator output.",
    )
    parser.add_argument(
        "files", nargs="*", type=Path, help="saved logs or simulator output (default: stdin)"
    )
    parser.add_argument(
        "--all-outcomes",
        action="store_true",
        help="also count busy and failed turns (fixed prompts after an engine rejection "
        "or timeout); by default only answered, abstained and too_long turns count",
    )
    args = parser.parse_args(argv)
    outcomes = None if args.all_outcomes else ANSWER_OUTCOMES
    samples: dict[str, list[float]] = {}
    sources = [path.read_text().splitlines() for path in args.files] or [sys.stdin]
    for source in sources:
        for stage, values in parse_lines(source, outcomes).items():
            samples.setdefault(stage, []).extend(values)
    json.dump(summarize(samples), sys.stdout, indent=2)
    print()
