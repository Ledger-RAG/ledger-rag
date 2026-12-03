"""Client for the Ledger engine's public contract (``POST /v1/query``, ``profile=voice``).

Voice never imports engine internals: it validates the documented response shape
itself (checked against generated engine fixtures in tests) and speaks only the
validated ``answer`` field or a fixed phrase.
"""

import re
import time
from dataclasses import dataclass
from typing import Literal

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ledger_voice.config import VoiceSettings

logger = structlog.get_logger()

# Fixed phrases: the only text voice speaks that did not come from a validated answer.
ABSTENTION_PROMPT = "I'm sorry, I couldn't find that in the documents I'm allowed to use."
TOO_LONG_PROMPT = (
    "That answer is too detailed to read out over the phone. Please use the chat workspace."
)
BUSY_PROMPT = "I'm sorry, I'm handling a lot of requests right now. Please try again in a moment."
FAILURE_PROMPT = "I'm sorry, something went wrong on my side. Please try again in a moment."

_CITATION = re.compile(r"\s*\[C\d+\]")
# Markdown that carries no meaning when spoken. Comparison and approximation signs do
# carry meaning ("> 20%", "~5%"), so they become words instead of being dropped.
_BLOCK_MARKUP = re.compile(r"(?m)^[ \t]*(?:#{1,6}|>+(?![ \t]*[\d$\u20ac\u00a3\u00a5.]))[ \t]+")
_MARKUP = re.compile(r"[*_#`|]+|~~")
_SYMBOLS = (
    ("\u2265", " at least "),
    ("\u2264", " at most "),
    (">=", " at least "),
    ("<=", " at most "),
    (">", " more than "),
    ("<", " less than "),
    ("~", " about "),
)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_LAST_WORD = re.compile(r"(\S+)$")
# A period after these (or after a single letter, as in "U.S.") rarely ends a sentence.
_ABBREVIATIONS = frozenset(
    (
        "inc co corp ltd llc plc vs no nos mr mrs ms dr st jr sr approx est fig dept etc "
        "jan feb mar apr jun jul aug sep sept oct nov dec sec art vol ex avg yr yrs mo"
    ).split()
)
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?%])")
# Frequent STT output on noise; never worth an engine round trip.
_NOISE = {"you", "thank you", "thanks for watching", "thank you for watching", "uh", "um", "hmm"}

Outcome = Literal["answered", "abstained", "too_long", "busy", "failed", "unauthorized"]


class EngineAnswer(BaseModel):
    """The subset of the engine ``Answer`` contract voice relies on."""

    model_config = ConfigDict(extra="ignore")

    answer: str = Field(max_length=900_000)
    abstained: bool
    profile: Literal["voice", "chat"]
    request_id: str = Field(max_length=200)


@dataclass(frozen=True)
class Reply:
    text: str
    outcome: Outcome
    engine_ms: float
    request_id: str | None = None
    close_code: int | None = None


def _plain(text: str) -> str:
    text = _BLOCK_MARKUP.sub("", _CITATION.sub("", text))
    text = _MARKUP.sub(" ", text)
    for symbol, words in _SYMBOLS:
        text = text.replace(symbol, words)
    return " ".join(text.split())


def _sentence_ends(text: str) -> list[int]:
    """End offsets of sentences; decimals ("12.4") and abbreviations never end one."""
    ends = []
    for match in _SENTENCE_END.finditer(text):
        word = _LAST_WORD.search(text, 0, match.start())
        token = word.group(1).rsplit(".", 1)[-1].lower() if word else ""
        if match.group() == "." and (
            len(token) == 1 and token.isalpha() or token in _ABBREVIATIONS
        ):
            continue
        ends.append(match.end())
    return ends


def is_meaningful(transcript: str) -> bool:
    normalized = " ".join(re.sub(r"[^\w\s]", " ", transcript.lower()).split())
    return sum(char.isalnum() for char in normalized) >= 2 and normalized not in _NOISE


def to_speakable(answer: EngineAnswer, max_chars: int) -> tuple[str, Outcome]:
    """Strip citation markers and markup; never cut a validated sentence in half.

    An answer longer than ``max_chars`` is shortened only at a sentence boundary that
    keeps at least one complete sentence; otherwise the caller hears TOO_LONG_PROMPT.
    """
    if answer.abstained or answer.profile != "voice":
        return ABSTENTION_PROMPT, "abstained"
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", _plain(answer.answer))
    if not text:
        return ABSTENTION_PROMPT, "abstained"
    if len(text) <= max_chars:
        return text, "answered"
    ends = [end for end in _sentence_ends(text) if end <= max_chars]
    if not ends:
        return TOO_LONG_PROMPT, "too_long"
    return text[: ends[-1]].strip(), "answered"


class EngineClient:
    """Keeps one HTTP/1.1 keep-alive pool to the engine for the service lifetime."""

    def __init__(
        self, settings: VoiceSettings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        token = settings.engine_token.get_secret_value() if settings.engine_token else ""
        self._client = httpx.AsyncClient(
            base_url=settings.engine_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=httpx.Timeout(settings.engine_timeout_seconds, connect=2.0),
            follow_redirects=False,
            transport=transport,
            limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=60),
        )

    async def answer(self, transcript: str) -> Reply:
        question = transcript.strip()[: self._settings.max_transcript_chars]
        start = time.perf_counter()
        try:
            response = await self._client.post(
                "/v1/query", json={"question": question, "profile": "voice"}
            )
        except httpx.HTTPError:
            return Reply(FAILURE_PROMPT, "failed", _ms(start), close_code=1013)
        elapsed = _ms(start)
        if response.status_code in (401, 403):
            # Service credential is invalid or lacks the reader role: never speak, close 1008.
            logger.error("voice_engine_auth_failed", status_code=response.status_code)
            return Reply("", "unauthorized", elapsed, close_code=1008)
        if response.status_code == 429:
            return Reply(BUSY_PROMPT, "busy", elapsed, close_code=1013)
        if response.status_code >= 500:
            return Reply(FAILURE_PROMPT, "failed", elapsed, close_code=1013)
        if response.status_code != 200:
            return Reply(FAILURE_PROMPT, "failed", elapsed)
        try:
            answer = EngineAnswer.model_validate_json(response.content)
        except ValidationError:
            return Reply(FAILURE_PROMPT, "failed", elapsed)
        text, outcome = to_speakable(answer, self._settings.max_spoken_chars)
        return Reply(text, outcome, elapsed, answer.request_id)

    async def close(self) -> None:
        await self._client.aclose()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
