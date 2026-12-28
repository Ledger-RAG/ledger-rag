"""Client for the Ledger engine's public contract (``POST /v1/query``, ``profile=voice``).

Voice never imports engine internals: it validates the documented response shape
itself (checked against generated engine fixtures in tests) and speaks only the
validated ``answer`` field or a fixed phrase.
"""

import asyncio
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Literal, NamedTuple

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ledger_voice.config import VoiceSettings
from ledger_voice.spoken import spoken

logger = structlog.get_logger()

# Fixed phrases: the only text voice speaks that did not come from a validated answer.
ABSTENTION_PROMPT = "I'm sorry, I couldn't find that in the documents I'm allowed to use."
TOO_LONG_PROMPT = (
    "That answer is too detailed to read out over the phone. Please use the chat workspace."
)
BUSY_PROMPT = "I'm sorry, I'm handling a lot of requests right now. Please try again in a moment."
FAILURE_PROMPT = "I'm sorry, something went wrong on my side. Please try again in a moment."
# The engine refuses some questions (400 and 422), most often for personal data.
BLOCKED_PROMPT = (
    "I couldn't take that question. Please ask it again without personal details "
    "such as account or ID numbers."
)
MORE_PROMPT = "There is more. Say continue to hear it."

# A retry is worth it only while the caller would not notice the wait.
MAX_RETRY_AFTER_SECONDS = 1.0
# Below the engine's idle keep-alive, so a warm request is sent only when it could matter.
WARM_INTERVAL_SECONDS = 4.0

_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_LAST_WORD = re.compile(r"(\S+)$")
# A period after these (or after a single letter, as in "U.S.") rarely ends a sentence.
_ABBREVIATIONS = frozenset(
    (
        "inc co corp ltd llc plc vs no nos mr mrs ms dr st jr sr approx est fig dept etc "
        "jan feb mar apr jun jul aug sep sept oct nov dec sec art vol ex avg yr yrs mo"
    ).split()
)
# Frequent STT output on noise, fillers and backchannels; never worth an engine round trip.
_NOISE_PHRASES = {"you", "thank you", "thanks for watching", "thank you for watching"}
_FILLERS = frozenset("uh um umm hmm hm mm mhm huh ah er oh yeah yes yep ok okay right".split())

Outcome = Literal[
    "answered", "abstained", "truncated", "too_long", "blocked", "busy", "failed", "unauthorized"
]


class EngineCitation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(max_length=2000)
    published_at: date


class EngineAnswer(BaseModel):
    """The subset of the engine ``Answer`` contract voice relies on."""

    model_config = ConfigDict(extra="ignore")

    answer: str = Field(max_length=900_000)
    abstained: bool
    profile: Literal["voice", "chat"]
    request_id: str = Field(max_length=200)
    citations: list[EngineCitation] = Field(default_factory=list, max_length=200)


@dataclass(frozen=True)
class Reply:
    text: str
    outcome: Outcome
    engine_ms: float
    request_id: str | None = None
    close_code: int | None = None
    # What did not fit; the caller can ask to hear it.
    rest: str = ""


class Speakable(NamedTuple):
    text: str
    outcome: Outcome
    rest: str = ""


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
    words = re.sub(r"[^\w\s]", " ", transcript.lower()).split()
    return (
        sum(char.isalnum() for word in words for char in word) >= 2
        and " ".join(words) not in _NOISE_PHRASES
        and not all(word in _FILLERS for word in words)
    )


def next_chunk(text: str, max_chars: int) -> Speakable:
    """The next part of an answer that fits, cut only between sentences."""
    if len(text) <= max_chars:
        return Speakable(text, "answered")
    ends = [end for end in _sentence_ends(text) if end <= max_chars]
    if not ends:
        return Speakable(TOO_LONG_PROMPT, "too_long")
    head, rest = text[: ends[-1]].strip(), text[ends[-1] :].strip()
    return Speakable(f"{head} {MORE_PROMPT}", "truncated", rest)


def _source_phrase(citation: EngineCitation) -> str:
    title = spoken(citation.title).rstrip(".")
    published = citation.published_at
    return f"That's from {title}, published {published:%B} {published.year}."


def to_speakable(answer: EngineAnswer, max_chars: int) -> Speakable:
    """Render for speech and name the first source; never cut a sentence in half.

    An answer longer than ``max_chars`` is read up to a sentence boundary and the caller is
    told that there is more; with no complete sentence in reach they hear TOO_LONG_PROMPT.
    """
    if answer.abstained or answer.profile != "voice":
        return Speakable(ABSTENTION_PROMPT, "abstained")
    text = spoken(answer.answer)
    if not text:
        return Speakable(ABSTENTION_PROMPT, "abstained")
    source = _source_phrase(answer.citations[0]) if answer.citations else ""
    if source and len(text) + len(source) < max_chars:
        return Speakable(f"{text} {source}", "answered")
    head = next_chunk(text, max_chars)
    if head.outcome == "truncated" and source:
        return head._replace(rest=f"{head.rest} {source}")
    return head


class EngineClient:
    """Keeps one HTTP/1.1 keep-alive pool to the engine for the service lifetime."""

    def __init__(
        self, settings: VoiceSettings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._used = float("-inf")  # when the pool last carried a request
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
        response = await self._query(question, start)
        elapsed = _ms(start)
        # A slow or busy engine keeps the caller on the line; the call's answer step ends it
        # only after several failures in a row.
        if response is None:
            return Reply(FAILURE_PROMPT, "failed", elapsed)
        if response.status_code in (401, 403):
            # Service credential is invalid or lacks the reader role: never speak, close 1008.
            logger.error("voice_engine_auth_failed", status_code=response.status_code)
            return Reply("", "unauthorized", elapsed, close_code=1008)
        if response.status_code in (429, 503):
            return Reply(BUSY_PROMPT, "busy", elapsed)
        if response.status_code in (400, 422):
            return Reply(BLOCKED_PROMPT, "blocked", elapsed)
        if response.status_code != 200:
            return Reply(FAILURE_PROMPT, "failed", elapsed)
        try:
            answer = EngineAnswer.model_validate_json(response.content)
        except ValidationError:
            return Reply(FAILURE_PROMPT, "failed", elapsed)
        text, outcome, rest = to_speakable(answer, self._settings.max_spoken_chars)
        return Reply(text, outcome, elapsed, answer.request_id, rest=rest)

    async def _query(self, question: str, start: float) -> httpx.Response | None:
        """One query within the deadline, retried once if that can plausibly help."""
        deadline = start + self._settings.engine_timeout_seconds
        response: httpx.Response | None = None
        for attempt in (1, 2):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            self._used = time.monotonic()
            try:
                async with asyncio.timeout(remaining):
                    response = await self._client.post(
                        "/v1/query", json={"question": question, "profile": "voice"}
                    )
            except httpx.RemoteProtocolError:
                response = None  # the pooled connection was closed under us
                continue
            except (httpx.HTTPError, TimeoutError):
                return None
            wait = _retry_after(response)
            if attempt == 2 or wait is None or wait >= deadline - time.perf_counter():
                break
            await asyncio.sleep(wait)
        return response

    async def warm(self) -> None:
        """Have a connection to the engine open before the question needs one."""
        if time.monotonic() - self._used < WARM_INTERVAL_SECONDS:
            return
        self._used = time.monotonic()
        try:
            await self._client.get("/health/live", timeout=2.0)
        except httpx.HTTPError:
            logger.warning("voice_engine_warm_failed")

    async def close(self) -> None:
        await self._client.aclose()


def _retry_after(response: httpx.Response) -> float | None:
    if response.status_code not in (429, 503):
        return None
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return seconds if 0 <= seconds <= MAX_RETRY_AFTER_SECONDS else None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
