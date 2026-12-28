"""Per-stage reply latency for ADR 0006 gate 5, and a parser that summarizes it.

The service marks each turn with a spoken reply at five points on one monotonic clock:

1. the VAD decides the caller stopped speaking (after ``stop_secs`` of silence);
2. the answer step commits the turn;
3. the engine replies (``engine_ms`` comes from the engine client);
4. TTS produces its first audio for the reply;
5. the transport writes the first reply ``media`` message to the WebSocket.

4 and 5 are the reply's own audio, never a filler's. TTS gives each spoken text its own
context id, which identifies the audio at TTS. The transport drops that id, so a mark is
queued just ahead of the reply's first audio; the next ``media`` written after the mark
reaches the socket is the reply's. The mark itself is never sent to the caller.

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
* ``filler``: whether "One moment." was spoken while the engine worked;
* ``first_sound_ms``: with a filler, caller's estimated end of speech -> the filler's
  first media; otherwise empty. The stages above are unaffected by it.

The simulator cannot tell a filler from a reply: its figure is the time to the first
sound of either.

A turn that is interrupted, or that produces no audio, logs nothing. If TTS audio
arrives but the reply's cannot be identified, the stages that need it are empty rather
than guessed. The service also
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
    "first_sound_ms",
)
SIMULATOR_STAGE = "end_of_audio_to_first_reply_ms"
# Turns whose engine time measures an answer; busy and failed turns speak a fixed prompt
# after a rejection or a client timeout.
ANSWER_OUTCOMES = frozenset({"answered", "abstained", "truncated", "too_long"})

Fields = dict[str, float | int | str | None]  # bool is an int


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
    reply_text: str | None = None
    filler_text: str | None = None
    first_sound: float | None = None  # the filler's first media
    heard_tts: bool = False  # some TTS audio arrived after the reply was requested
    contexts: dict[str, str] = field(default_factory=dict)  # TTS context -> kind
    marked: set[str] = field(default_factory=set)  # kinds whose audio has been marked
    armed: set[str] = field(default_factory=set)  # marks the socket has reached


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
    _speech: tuple[float, float] | None = None  # latest VAD stop not yet committed
    _turns: int = 0

    def reset(self) -> None:
        """An interruption or a discarded turn: drop the unfinished turn."""
        self._turn = _Turn()

    def speech_ended(self, stop_secs: float) -> None:
        # The latest VAD stop before the turn commits is the end of the turn's speech. It
        # leaves a turn in flight alone, so noise while the engine works loses nothing.
        self._speech = (self.clock(), max(0.0, stop_secs))

    def turn_committed(self) -> None:
        """A question goes to the engine: it replaces any turn still in flight."""
        self.flush()
        self._turns += 1
        speech_end, stop_secs = self._speech or (None, 0.0)
        self._speech = None
        self._turn = _Turn(speech_end=speech_end, stop_secs=stop_secs, committed=self.clock())

    def engine_replied(self, engine_ms: float, outcome: str) -> None:
        if self._turn.committed is not None and self._turn.engine_ms is None:
            self._turn.engine_ms = round(engine_ms, 1)
            self._turn.outcome = outcome

    def filler_requested(self, text: str) -> None:
        if self._turn.committed is not None and self._turn.engine_ms is None:
            self._turn.filler_text = text

    def speech_requested(self, text: str) -> None:
        if self._turn.engine_ms is not None and self._turn.requested is None:
            self._turn.requested, self._turn.reply_text = self.clock(), text

    def speech_announced(self, text: str, context_id: str | None) -> None:
        """TTS is about to speak ``text`` as ``context_id``."""
        kinds = {self._turn.filler_text: "filler", self._turn.reply_text: "reply"}
        if context_id and text in kinds:
            self._turn.contexts[context_id] = kinds[text]

    def tts_audio(self, context_id: str | None) -> str | None:
        """Returns the mark to queue ahead of this audio, if it is the first of the
        reply or the filler."""
        turn = self._turn
        turn.heard_tts = turn.heard_tts or turn.requested is not None
        kind = turn.contexts.get(context_id or "")
        if kind is None or kind in turn.marked:
            return None
        turn.marked.add(kind)
        if kind == "reply":
            turn.first_tts_audio = self.clock()
        return f"{self._turns}:{kind}"

    def audio_marked(self, mark: str) -> None:
        number, _, kind = mark.partition(":")
        if number == str(self._turns) and kind in self._turn.marked:
            self._turn.armed.add(kind)

    @property
    def awaiting_audio_send(self) -> bool:
        return bool(self._turn.armed)

    def audio_sent(self) -> None:
        turn = self._turn
        if "filler" in turn.armed:
            turn.armed.discard("filler")
            turn.first_sound = self.clock()
        elif "reply" in turn.armed:
            self._record(self.clock())

    def flush(self) -> None:
        """Record a turn whose reply audio could not be told apart, without those stages."""
        if self._turn.heard_tts and self._turn.first_tts_audio is None:
            self._record(None)

    def _record(self, sent: float | None) -> None:
        turn = self._turn
        speech_end = None if turn.speech_end is None else turn.speech_end - turn.stop_secs
        record: Fields = {
            "outcome": turn.outcome,
            "vad_stop_ms": None if turn.speech_end is None else round(turn.stop_secs * 1000, 1),
            "turn_commit_ms": _ms(turn.speech_end, turn.committed),
            "engine_ms": turn.engine_ms,
            "tts_first_byte_ms": _ms(turn.requested, turn.first_tts_audio),
            "transport_ms": _ms(turn.first_tts_audio, sent),
            "server_ms": _ms(speech_end, sent),
            "filler": turn.filler_text is not None,
            "first_sound_ms": _ms(speech_end, turn.first_sound),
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
        "or timeout); by default only answered, abstained, truncated and too_long turns count",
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
