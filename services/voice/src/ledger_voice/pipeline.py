"""Pipecat pipeline for one call: telephony audio in, validated speech out.

    transport in -> VAD -> STT -> EngineAnswer (turn detection + answer) -> TTS
        -> [latency probe] -> transport out

There is deliberately no LLM service (ADR 0006). ``assert_speech_path`` enforces
that structure for every pipeline built here, failing the call rather than
running a pipeline that could speak unvalidated text.
"""

from collections.abc import Sequence

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    OutputTransportMessageFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.llm_service import LLMService
from pipecat.services.tts_service import TTSService

from ledger_voice.answer import EngineAnswerProcessor
from ledger_voice.config import VoiceSettings
from ledger_voice.latency import TurnLatency

TELEPHONY_SAMPLE_RATE = 8000
# A message queued between audio frames for the socket wrapper; never sent to Twilio.
AUDIO_MARK_EVENT = "ledger_audio_mark"


class UnsafePipelineError(RuntimeError):
    """The pipeline could speak text that did not come from the answer step."""


def assert_speech_path(processors: Sequence[FrameProcessor]) -> None:
    if any(isinstance(p, LLMService) for p in processors):
        raise UnsafePipelineError("Voice pipelines must not contain an LLM service")
    tts = [i for i, p in enumerate(processors) if isinstance(p, TTSService)]
    answers = [i for i, p in enumerate(processors) if isinstance(p, EngineAnswerProcessor)]
    if len(tts) != 1 or len(answers) != 1 or answers[0] != tts[0] - 1:
        raise UnsafePipelineError("Exactly one EngineAnswer step must feed the only TTS service")


class TTSAudioProbe(FrameProcessor):
    """Identifies the reply's (and filler's) audio by TTS context and queues a mark ahead
    of its first frame; passes every frame on unchanged."""

    def __init__(self, latency: TurnLatency) -> None:
        super().__init__()
        self._latency = latency

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, AggregatedTextFrame):
            self._latency.speech_announced(frame.text, frame.context_id)
        elif isinstance(frame, TTSAudioRawFrame):
            mark = self._latency.tts_audio(frame.context_id)
            if mark is not None:
                message = {"event": AUDIO_MARK_EVENT, "mark": mark}
                await self.push_frame(OutputTransportMessageFrame(message=message), direction)
        await self.push_frame(frame, direction)


def speech_services(settings: VoiceSettings) -> tuple[FrameProcessor, TTSService]:
    """ElevenLabs Scribe v2 Realtime and Flash v2.5, both at the telephony rate."""
    settings.require_live()
    assert settings.elevenlabs_api_key is not None
    key = settings.elevenlabs_api_key.get_secret_value()
    stt = ElevenLabsRealtimeSTTService(
        api_key=key,
        sample_rate=TELEPHONY_SAMPLE_RATE,
        settings=ElevenLabsRealtimeSTTService.Settings(
            language=settings.stt_language, keyterms=settings.keyterms() or None
        ),
    )
    tts = ElevenLabsTTSService(
        api_key=key,
        sample_rate=TELEPHONY_SAMPLE_RATE,
        settings=ElevenLabsTTSService.Settings(
            voice=settings.tts_voice_id, model=settings.tts_model
        ),
    )
    return stt, tts


def build_pipeline(
    input_processor: FrameProcessor,
    output_processor: FrameProcessor,
    answer: EngineAnswerProcessor,
    *,
    stt: FrameProcessor,
    tts: TTSService,
    latency: TurnLatency | None = None,
    vad_params: VADParams | None = None,
) -> Pipeline:
    processors: list[FrameProcessor] = [
        input_processor,
        VADProcessor(
            vad_analyzer=SileroVADAnalyzer(sample_rate=TELEPHONY_SAMPLE_RATE, params=vad_params)
        ),
        stt,
        answer,
        tts,
        *([TTSAudioProbe(latency)] if latency is not None else []),
        output_processor,
    ]
    assert_speech_path(processors)
    return Pipeline(processors)
