"""The answer step: turn detection plus the only producer of speech (ADR 0006).

``EngineAnswerProcessor`` extends Pipecat's ``UserTurnProcessor``, so the decision
that a caller's turn is over is made in the same processor that collects the
transcript. Pipecat delivers system frames (turn and VAD events) ahead of queued
data frames (transcripts); deciding the turn end elsewhere would race the last
transcript. When a turn ends it either handles a fixed request itself (greeting,
goodbye, repeat...) or asks the engine once, and emits ``TTSSpeakFrame``s holding the
validated answer or fixed phrases. Because it sits directly before TTS and refuses to
forward any text frame, neither transcripts nor model tokens can ever be spoken.

A caller's question is never lost to a sound. Only words interrupt: noise and fillers
neither stop playback nor cancel the engine call, and a reply that is ready while the
caller is making a sound waits until they are done. A question that continues before
its reply has started playing is asked again as one question.
"""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Protocol

import structlog
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from ledger_voice import dialog
from ledger_voice.engine import FAILURE_PROMPT, Reply, is_meaningful, next_chunk
from ledger_voice.latency import TurnLatency

logger = structlog.get_logger()


class Answerer(Protocol):
    async def answer(self, transcript: str) -> Reply: ...


ReplyHook = Callable[[str, Reply], Awaitable[None]]
CloseHook = Callable[[int], Awaitable[None]]
Hook = Callable[[], Coroutine[Any, Any, None]]


def voice_turn_strategies(turn_analyzer: BaseTurnAnalyzer) -> UserTurnStrategies:
    """VAD or a transcript starts a turn, the turn model ends it.

    Starting a turn never interrupts: the answer step interrupts once it has heard words.
    """
    return UserTurnStrategies(
        start=[
            VADUserTurnStartStrategy(enable_interruptions=False),
            TranscriptionUserTurnStartStrategy(enable_interruptions=False),
        ],
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=turn_analyzer)],
    )


class EngineAnswerProcessor(UserTurnProcessor):
    def __init__(
        self,
        engine: Answerer,
        *,
        max_transcript_chars: int = 600,
        max_spoken_chars: int = 400,
        max_failures: int = 3,
        filler_after: float = 0.0,
        silence_prompt_after: float = 0.0,
        transcript_grace: float = 1.0,
        speech_timeout: float = 6.0,
        on_reply: ReplyHook | None = None,
        on_close: CloseHook | None = None,
        on_transfer: Hook | None = None,
        on_speech: Hook | None = None,
        on_mute: Hook | None = None,
        user_turn_strategies: UserTurnStrategies | None = None,
        latency: TurnLatency | None = None,
    ) -> None:
        super().__init__(
            user_turn_strategies=user_turn_strategies,
            user_idle_timeout=silence_prompt_after,
        )
        self._engine = engine
        self._max_chars = max_transcript_chars
        self._max_spoken = max_spoken_chars
        self._max_failures = max_failures
        self._filler_after = filler_after
        self._grace = transcript_grace
        self._on_reply = on_reply
        self._on_close = on_close
        self._on_transfer = on_transfer
        self._on_speech = on_speech
        self._on_mute = on_mute
        self._speech_timeout = speech_timeout
        self._mute_task: asyncio.Task[None] | None = None
        self._latency = latency

        self._parts: list[str] = []  # the current turn's final transcripts
        self._heard_words = False  # including interim ones
        self._task: asyncio.Task[None] | None = None
        self._question: str | None = None  # asked, and its reply not yet playing
        self._reply_queued = False
        self._last_reply = ""
        self._rest = ""
        self._failures = 0
        self._silences = 0
        self._playing = False  # speech is queued or audible
        self._audible = False
        self._caller_sounding = False
        self._floor = asyncio.Event()  # set while a reply may start
        self._floor.set()
        self._grace_task: asyncio.Task[None] | None = None

        self.add_event_handler("on_user_turn_stopped", self._turn_stopped)
        self.add_event_handler("on_user_turn_idle", self._caller_silent)

    @property
    def pending(self) -> bool:
        return self._task is not None and not self._task.done()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # Collect before the turn controller sees the frame, so a turn that ends on
        # this transcript already has it.
        if isinstance(frame, TranscriptionFrame):
            self._collect(frame.text)
            await self._heard(" ".join(self._parts))
        elif isinstance(frame, InterimTranscriptionFrame):
            await self._heard(frame.text)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._caller_sounding = True
            self._floor.clear()
            await self._cancel_grace()
            if self._on_speech is not None:
                self.create_task(self._on_speech(), "engine_warm")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._caller_sounding = False
            if self._latency is not None:
                self._latency.speech_ended(frame.stop_secs)
            await self._cancel_grace()
            self._grace_task = self.create_task(self._await_words(), "transcript_grace")
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._playing = self._audible = True
            await self._cancel_mute_watch()
            if self._reply_queued:
                self._question, self._reply_queued = None, False
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._playing = self._audible = False
        elif isinstance(frame, (InterruptionFrame, EndFrame, CancelFrame)):
            self._parts.clear()
            self._heard_words = self._playing = self._audible = False
            if self._latency is not None:
                self._latency.reset()
            await self._cancel_answer()
            await self._cancel_grace()
            await self._cancel_mute_watch()
        await super().process_frame(frame, direction)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TextFrame):
                return  # transcripts and any other text never travel on towards TTS
            if isinstance(frame, TTSSpeakFrame):
                self._playing = True
                self._watch_for_speech()
        await super().push_frame(frame, direction)

    async def _say(self, text: str) -> None:
        await self.push_frame(TTSSpeakFrame(text, append_to_context=False))

    async def _heard(self, text: str) -> None:
        """Words, unlike noise, stop playback and keep a pending reply back."""
        if not is_meaningful(text):
            # A filler on its own: nothing more is coming that could matter.
            if not self._caller_sounding and not self._heard_words:
                await self._cancel_grace()
                self._floor.set()
            return
        self._heard_words = True
        self._silences = 0
        self._floor.clear()
        if self._playing:
            self._playing = self._audible = False
            if self._latency is not None:
                self._latency.reset()
            await self._cancel_mute_watch()
            # Broadcast without resetting this processor's own queue of transcripts.
            await self.broadcast_frame(InterruptionFrame)

    def _watch_for_speech(self) -> None:
        """Speech that never becomes audible means text-to-speech has failed."""
        if self._on_mute is None or self._audible:
            return
        if self._mute_task is None or self._mute_task.done():
            self._mute_task = self.create_task(self._await_speech(self._on_mute), "speech_watch")

    async def _await_speech(self, on_mute: Hook) -> None:
        await asyncio.sleep(self._speech_timeout)
        self._mute_task = None
        await on_mute()

    async def _cancel_mute_watch(self) -> None:
        if self._mute_task is not None and not self._mute_task.done():
            await self.cancel_task(self._mute_task)
        self._mute_task = None

    async def _await_words(self) -> None:
        """A sound that brings no transcript gives the floor back."""
        await asyncio.sleep(self._grace)
        if not self._heard_words and not self._caller_sounding:
            self._floor.set()

    async def _cancel_grace(self) -> None:
        if self._grace_task is not None and not self._grace_task.done():
            await self.cancel_task(self._grace_task)
        self._grace_task = None

    async def _turn_stopped(self, _processor: Any, _strategy: Any) -> None:
        transcript = " ".join(self._parts).strip()
        self._parts.clear()
        self._heard_words = False
        if is_meaningful(transcript):
            await self._handle(transcript)
        else:
            # The bot may not speak again by itself, so restart the silence timer.
            await self._user_idle_controller.wait_for_user()  # type: ignore[no-untyped-call]
        if not self._caller_sounding:
            await self._cancel_grace()
            self._floor.set()

    async def _handle(self, transcript: str) -> None:
        intent = dialog.classify(transcript)
        if intent == "stop":
            return  # playback has stopped; a pending answer still comes
        if self.pending and intent in ("greeting", "repeat", "continue"):
            await self._say(dialog.STILL_WORKING_PROMPT)
        elif intent == "greeting":
            await self._say(dialog.HELLO_PROMPT)
        elif intent == "repeat":
            await self._say(self._last_reply or dialog.NOTHING_TO_REPEAT_PROMPT)
        elif intent == "continue":
            await self._read_on()
        elif intent == "goodbye":
            await self._drop_question()
            await self._say(dialog.GOODBYE_PROMPT)
            if self._on_close is not None:
                await self._on_close(1000)
        elif intent == "agent":
            await self._drop_question()
            if self._on_transfer is not None:
                await self._on_transfer()
            else:
                await self._say(dialog.NO_TRANSFER_PROMPT)
        else:
            await self._ask(transcript)

    async def _ask(self, transcript: str) -> None:
        if self._question is not None:
            merged = f"{self._question} {transcript}"
            if len(merged) <= self._max_chars:
                transcript = merged
        await self._drop_question()
        self._question, self._rest = transcript, ""
        if self._latency is not None:
            self._latency.turn_committed()
        self._task = self.create_task(self._answer(transcript), "engine_answer")

    async def _read_on(self) -> None:
        if not self._rest:
            await self._say(dialog.NOTHING_MORE_PROMPT)
            return
        text, _, self._rest = next_chunk(self._rest, self._max_spoken)
        self._last_reply = text
        await self._say(text)

    async def _caller_silent(self, _processor: Any) -> None:
        if self.pending:
            return
        self._silences += 1
        if self._silences == 1:
            await self._say(dialog.STILL_THERE_PROMPT)
        elif self._silences == 2 and self._on_close is not None:
            await self._say(dialog.SILENCE_GOODBYE_PROMPT)
            await self._on_close(1000)

    def _collect(self, text: str) -> None:
        used = sum(len(part) + 1 for part in self._parts)
        room = self._max_chars - used
        if room > 0 and text.strip():
            self._parts.append(text.strip()[:room])

    async def _fill_silence(self) -> None:
        await asyncio.sleep(self._filler_after)
        if self._floor.is_set() and not self._playing:
            if self._latency is not None:
                self._latency.filler_requested(dialog.FILLER_PROMPT)
            await self._say(dialog.FILLER_PROMPT)

    async def _engine_reply(self, transcript: str) -> Reply:
        filler = (
            self.create_task(self._fill_silence(), "engine_filler") if self._filler_after else None
        )
        try:
            return await self._engine.answer(transcript)
        except Exception as exc:  # the caller must hear something; class only in logs
            logger.error("voice_answer_failed", error_class=type(exc).__name__)
            return Reply(FAILURE_PROMPT, "failed", 0.0)
        finally:
            if filler is not None and not filler.done():
                await self.cancel_task(filler)

    async def _answer(self, transcript: str) -> None:
        try:
            reply = await self._engine_reply(transcript)
            if self._latency is not None:
                self._latency.engine_replied(reply.engine_ms, reply.outcome)
            await self._floor.wait()
            if self._on_reply is not None:
                await self._on_reply(transcript, reply)
            close_code = reply.close_code
            self._failures = self._failures + 1 if reply.outcome in ("busy", "failed") else 0
            if self._failures >= self._max_failures:
                close_code = close_code or 1013
            if reply.text:
                if self._latency is not None:
                    self._latency.speech_requested(reply.text)
                self._last_reply, self._rest = reply.text, reply.rest
                if self._audible:  # the filler is still playing; the reply follows it
                    self._question = None
                else:
                    self._reply_queued = True
                await self._say(reply.text)
            if close_code is not None and self._on_close is not None:
                await self._on_close(close_code)
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def _drop_question(self) -> None:
        self._question, self._reply_queued = None, False
        await self._cancel_answer()

    async def _cancel_answer(self) -> None:
        if self._task is not None and not self._task.done():
            await self.cancel_task(self._task)
        self._task = None
