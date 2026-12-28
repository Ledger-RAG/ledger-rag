"""Turn sequences a real call produces, driven through the production turn strategies.

Only the end-of-turn model is a stub (it always says "complete" at a VAD stop).
"""

import asyncio
from typing import Any

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from ledger_voice import dialog
from ledger_voice.answer import EngineAnswerProcessor, voice_turn_strategies
from ledger_voice.engine import MORE_PROMPT, Reply

QUESTION = "What was Aurora revenue in 2024?"


class Complete:
    params = None

    def set_sample_rate(self, rate: int) -> None: ...

    def append_audio(self, audio: bytes, is_speech: bool) -> EndOfTurnState:
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, None]:
        return EndOfTurnState.COMPLETE, None

    def update_vad_start_secs(self, secs: float) -> None: ...

    def clear(self) -> None: ...

    async def cleanup(self) -> None: ...


class Engine:
    def __init__(self, delay: float = 0.6, replies: list[Reply] | None = None) -> None:
        self.delay, self.replies = delay, replies or []
        self.asked: list[str] = []
        self.finished: list[str] = []

    async def answer(self, transcript: str) -> Reply:
        self.asked.append(transcript)
        await asyncio.sleep(self.delay)
        self.finished.append(transcript)
        return self.replies.pop(0) if self.replies else Reply(f"A: {transcript}", "answered", 1.0)


def on() -> Frame:
    return VADUserStartedSpeakingFrame(start_secs=0.2)


def off() -> Frame:
    return VADUserStoppedSpeakingFrame(stop_secs=0.2)


def final(text: str) -> Frame:
    return TranscriptionFrame(text=text, user_id="c", timestamp="t", finalized=True)


def interim(text: str) -> Frame:
    return InterimTranscriptionFrame(text=text, user_id="c", timestamp="t")


def wait(seconds: float) -> SleepFrame:
    return SleepFrame(sleep=seconds)


def says(text: str) -> list[Any]:
    return [on(), wait(0.05), off(), wait(0.05), final(text)]


async def run(
    frames: list[Any], engine: Engine | None = None, **kwargs: Any
) -> tuple[Engine, list[str], int]:
    """Returns the engine, what was spoken and how many interruptions went downstream."""
    engine = engine or Engine()
    processor = EngineAnswerProcessor(
        engine,
        user_turn_strategies=voice_turn_strategies(Complete()),  # type: ignore[arg-type]
        transcript_grace=0.3,
        **kwargs,
    )
    down, _ = await run_test(processor, frames_to_send=frames)
    spoken = [f.text for f in down if isinstance(f, TTSSpeakFrame)]
    return engine, spoken, sum(isinstance(f, InterruptionFrame) for f in down)


async def test_noise_while_the_engine_works_keeps_the_answer() -> None:
    engine, spoken, interrupts = await run(
        [*says(QUESTION), wait(0.2), on(), wait(0.2), off(), wait(1.2)]
    )
    assert engine.finished == [QUESTION] and spoken == [f"A: {QUESTION}"] and interrupts == 0


async def test_a_filler_word_while_the_engine_works_keeps_the_answer() -> None:
    engine, spoken, _ = await run([*says(QUESTION), wait(0.2), *says("um"), wait(1.0)])
    assert engine.asked == [QUESTION] and spoken == [f"A: {QUESTION}"]


async def test_the_reply_is_held_while_the_caller_is_making_a_sound() -> None:
    engine, spoken, _ = await run([*says(QUESTION), wait(0.1), on(), wait(0.8)], Engine(delay=0.3))
    assert engine.finished == [QUESTION] and spoken == []


async def test_an_interim_word_during_playback_interrupts() -> None:
    _, _, interrupts = await run(
        [*says(QUESTION), wait(0.4), BotStartedSpeakingFrame(), interim("wait"), wait(0.2)],
        Engine(delay=0.1),
    )
    assert interrupts == 1


async def test_noise_during_playback_does_not_interrupt() -> None:
    _, spoken, interrupts = await run(
        [
            *says(QUESTION),
            wait(0.4),
            BotStartedSpeakingFrame(),
            on(),
            wait(0.2),
            off(),
            wait(0.2),
            *says("mm hmm"),
            wait(0.4),
        ],
        Engine(delay=0.1),
    )
    assert spoken == [f"A: {QUESTION}"] and interrupts == 0


async def test_real_words_during_playback_interrupt_and_are_answered_alone() -> None:
    engine, spoken, interrupts = await run(
        [
            *says(QUESTION),
            wait(0.4),
            BotStartedSpeakingFrame(),
            *says("And net income?"),
            wait(0.5),
            BotStoppedSpeakingFrame(),
        ],
        Engine(delay=0.1),
    )
    assert engine.asked == [QUESTION, "And net income?"] and interrupts == 1
    assert spoken[-1] == "A: And net income?"


async def test_a_pause_inside_a_question_merges_both_halves() -> None:
    engine, spoken, _ = await run(
        [*says("What was Aurora revenue"), wait(0.2), *says("in fiscal 2024?"), wait(1.2)]
    )
    merged = "What was Aurora revenue in fiscal 2024?"
    assert engine.asked[-1] == merged and engine.finished == [merged]
    assert spoken == [f"A: {merged}"]


async def test_a_transcript_without_vad_is_answered() -> None:
    engine, spoken, _ = await run([final(QUESTION), wait(1.2)])
    assert engine.asked == [QUESTION] and spoken == [f"A: {QUESTION}"]


async def test_a_late_first_segment_is_not_dropped() -> None:
    engine, spoken, _ = await run(
        [
            on(),
            wait(0.05),
            off(),
            wait(0.05),
            on(),
            wait(0.05),
            final("What was Aurora revenue"),
            wait(0.05),
            off(),
            wait(0.3),
            final("in fiscal 2024?"),
            wait(1.5),
        ]
    )
    merged = "What was Aurora revenue in fiscal 2024?"
    assert engine.finished == [merged] and spoken == [f"A: {merged}"]


async def test_hello_while_the_engine_works_does_not_cancel_the_answer() -> None:
    engine, spoken, _ = await run([*says(QUESTION), wait(0.2), *says("Hello?"), wait(1.0)])
    assert engine.asked == [QUESTION]
    assert spoken == [dialog.STILL_WORKING_PROMPT, f"A: {QUESTION}"]


async def test_greeting_repeat_and_goodbye_never_reach_the_engine() -> None:
    closed: list[int] = []

    async def on_close(code: int) -> None:
        closed.append(code)

    engine, spoken, _ = await run(
        [
            *says("Hello?"),
            wait(0.2),
            *says(QUESTION),
            wait(0.4),
            *says("Can you repeat that?"),
            wait(0.2),
            *says("Thanks, that's all. Goodbye."),
            wait(0.2),
        ],
        Engine(delay=0.1),
        on_close=on_close,
    )
    assert engine.asked == [QUESTION] and closed == [1000]
    assert spoken == [
        dialog.HELLO_PROMPT,
        f"A: {QUESTION}",
        f"A: {QUESTION}",
        dialog.GOODBYE_PROMPT,
    ]


async def test_agent_requests_transfer_or_say_that_they_cannot() -> None:
    engine, spoken, _ = await run([*says("Can I speak to a human agent please?"), wait(0.3)])
    assert engine.asked == [] and spoken == [dialog.NO_TRANSFER_PROMPT]
    transfers: list[bool] = []

    async def transfer() -> None:
        transfers.append(True)

    await run([*says("operator"), wait(0.3)], on_transfer=transfer)
    assert transfers == [True]


async def test_questions_that_merely_mention_an_agent_reach_the_engine() -> None:
    question = "Who is the registered agent of Aurora?"
    engine, _, _ = await run([*says(question), wait(0.5)], Engine(delay=0.1))
    assert engine.asked == [question]


async def test_continue_reads_the_rest_of_a_truncated_answer() -> None:
    reply = Reply("First. " + MORE_PROMPT, "truncated", 1.0, rest="Second.")
    engine, spoken, _ = await run(
        [*says(QUESTION), wait(0.4), *says("continue"), wait(0.3)],
        Engine(delay=0.1, replies=[reply]),
    )
    assert engine.asked == [QUESTION] and spoken[-1] == "Second."


async def test_a_slow_engine_gets_one_filler_then_the_answer() -> None:
    _, spoken, _ = await run([*says(QUESTION), wait(1.0)], filler_after=0.2)
    assert spoken == [dialog.FILLER_PROMPT, f"A: {QUESTION}"]


async def test_only_repeated_failures_end_the_call() -> None:
    closed: list[int] = []

    async def on_close(code: int) -> None:
        closed.append(code)

    failures = [Reply("Busy.", "busy", 1.0), Reply("Failed.", "failed", 1.0)] * 2
    frames: list[Any] = []
    for index in range(3):
        frames += [
            *says(f"Question number {index}?"),
            wait(0.3),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
        ]
    _, spoken, _ = await run(
        frames[:16], Engine(delay=0.05, replies=list(failures)), on_close=on_close
    )
    assert closed == [] and len(spoken) == 2
    await run(frames, Engine(delay=0.05, replies=list(failures)), on_close=on_close)
    assert closed == [1013]


async def test_an_unexpected_engine_error_is_audible() -> None:
    class Broken(Engine):
        async def answer(self, transcript: str) -> Reply:
            raise RuntimeError("boom")

    _, spoken, _ = await run([*says(QUESTION), wait(0.3)], Broken())
    assert len(spoken) == 1 and "went wrong" in spoken[0]


async def test_silence_is_prompted_once_and_then_ends_the_call() -> None:
    closed: list[int] = []

    async def on_close(code: int) -> None:
        closed.append(code)

    quiet = [BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), wait(0.5)]
    _, spoken, _ = await run([*quiet, *quiet], silence_prompt_after=0.2, on_close=on_close)
    assert spoken == [dialog.STILL_THERE_PROMPT, dialog.SILENCE_GOODBYE_PROMPT]
    assert closed == [1000]
