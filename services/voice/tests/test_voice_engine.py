import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from ledger_voice.config import VoiceSettings
from ledger_voice.engine import (
    ABSTENTION_PROMPT,
    BLOCKED_PROMPT,
    BUSY_PROMPT,
    FAILURE_PROMPT,
    MORE_PROMPT,
    TOO_LONG_PROMPT,
    EngineAnswer,
    EngineClient,
    is_meaningful,
    to_speakable,
)

ROOT = Path(__file__).resolve().parents[3]


def answer(text: str, *, abstained: bool = False, profile: str = "voice") -> EngineAnswer:
    return EngineAnswer(answer=text, abstained=abstained, profile=profile, request_id="r1")  # type: ignore[arg-type]


def test_speakable_strips_markers_and_never_cuts_a_sentence() -> None:
    speakable = to_speakable(answer("Revenue was **USD 120 million** [C1]."), 400)
    assert speakable == ("Revenue was 120 million US dollars.", "answered", "")
    two = "Revenue was 120 million in 2024 [C1]. It was 100 million in 2023 [C2]."
    # The caller is told that there is more, and can ask for it.
    assert to_speakable(answer(two), 40) == (
        f"Revenue was 120 million in 2024. {MORE_PROMPT}",
        "truncated",
        "It was 100 million in 2023.",
    )
    assert to_speakable(answer("x" * 100), 40) == (TOO_LONG_PROMPT, "too_long", "")


def test_the_first_source_is_named_when_it_fits() -> None:
    cited = EngineAnswer(
        answer="Revenue was $150M [C1].",
        abstained=False,
        profile="voice",
        request_id="r1",
        citations=[{"title": "Aurora Devices \u00b7 FY2025", "published_at": "2026-02-01"}],
    )
    source = "That's from Aurora Devices, fiscal year 2025, published February 2026."
    assert to_speakable(cited, 400).text == f"Revenue was 150 million dollars. {source}"
    assert to_speakable(cited, 60).text == "Revenue was 150 million dollars."


def test_abstained_empty_or_wrong_profile_answers_are_never_spoken() -> None:
    assert to_speakable(answer("anything", abstained=True), 400)[0] == ABSTENTION_PROMPT
    assert to_speakable(answer("[C1]"), 400)[0] == ABSTENTION_PROMPT
    # A chat-profile answer skipped the voice bounds; do not read it out.
    assert to_speakable(answer("Long chat answer.", profile="chat"), 400)[0] == ABSTENTION_PROMPT


@pytest.mark.parametrize(
    ("text", "meaningful"),
    [
        ("What was revenue in 2024?", True),
        ("um", False),
        ("Um, um.", False),
        ("Yeah, okay.", False),
        ("Thank you.", False),
        ("a", False),
    ],
)
def test_noise_transcripts_skip_the_engine(text: str, meaningful: bool) -> None:
    assert is_meaningful(text) is meaningful


def settings(**overrides: object) -> VoiceSettings:
    return VoiceSettings(engine_token=SecretStr("service-token"), **overrides)  # type: ignore[arg-type]


async def test_engine_client_contract_and_failure_mapping() -> None:
    seen: list[httpx.Request] = []
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "answer": "It was 5 [C1].",
                    "abstained": False,
                    "profile": "voice",
                    "request_id": "q1",
                    "citations": [],
                },
            ),
            httpx.Response(429, json={"detail": "Rate limit exceeded"}),
            httpx.Response(503, text="upstream detail that must not be spoken"),
            httpx.Response(200, text="not json"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(responses)

    client = EngineClient(settings(max_transcript_chars=20), httpx.MockTransport(handler))
    first = await client.answer("  What was the revenue figure for Aurora in fiscal 2024?  ")
    assert (first.text, first.outcome, first.request_id) == ("It was 5.", "answered", "q1")
    body = json.loads(seen[0].content)
    assert body == {"question": "What was the revenue", "profile": "voice"}
    assert seen[0].headers["Authorization"] == "Bearer service-token"
    assert seen[0].url.path == "/v1/query"
    assert (await client.answer("q")).text == BUSY_PROMPT
    assert (await client.answer("q")).text == BUSY_PROMPT
    assert (await client.answer("q")).text == FAILURE_PROMPT
    await client.close()


@pytest.mark.parametrize("status_code", [401, 403])
async def test_engine_auth_failures_never_speak_and_request_1008_close(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="invalid bearer secret")

    client = EngineClient(settings(), httpx.MockTransport(handler))
    reply = await client.answer("What was revenue?")
    assert (reply.text, reply.outcome, reply.close_code) == ("", "unauthorized", 1008)
    await client.close()


@pytest.mark.parametrize(
    ("outcome_source", "expected_text", "expected_outcome"),
    [
        (httpx.Response(429, text="secret quota exhausted"), BUSY_PROMPT, "busy"),
        (httpx.Response(503, text="secret capacity"), BUSY_PROMPT, "busy"),
        (httpx.Response(500, text="secret audit log down"), FAILURE_PROMPT, "failed"),
        (httpx.Response(504, text="secret upstream outage"), FAILURE_PROMPT, "failed"),
        (httpx.Response(400, text="secret personal data"), BLOCKED_PROMPT, "blocked"),
        (httpx.ReadTimeout("engine timed out"), FAILURE_PROMPT, "failed"),
        (httpx.ConnectError("connection refused: secret-host"), FAILURE_PROMPT, "failed"),
    ],
)
async def test_engine_unavailable_failures_speak_fixed_phrase_and_keep_the_call(
    outcome_source: httpx.Response | Exception,
    expected_text: str,
    expected_outcome: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(outcome_source, Exception):
            raise outcome_source
        return outcome_source

    client = EngineClient(settings(), httpx.MockTransport(handler))
    reply = await client.answer("What was revenue?")
    assert (reply.text, reply.outcome, reply.close_code) == (expected_text, expected_outcome, None)
    assert "secret" not in reply.text
    await client.close()


@pytest.mark.parametrize(("retry_after", "calls"), [("0", 2), ("1", 2), ("30", 1), (None, 1)])
async def test_a_short_retry_after_is_retried_once(retry_after: str | None, calls: int) -> None:
    seen: list[httpx.Request] = []
    headers = {} if retry_after is None else {"Retry-After": retry_after}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, headers=headers)

    client = EngineClient(settings(), httpx.MockTransport(handler))
    assert (await client.answer("What was revenue?")).outcome == "busy"
    assert len(seen) == calls
    await client.close()


async def test_a_dropped_pooled_connection_is_retried_within_the_deadline() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            raise httpx.RemoteProtocolError("server disconnected")
        return httpx.Response(429)

    client = EngineClient(settings(), httpx.MockTransport(handler))
    assert (await client.answer("What was revenue?")).outcome == "busy"
    assert len(seen) == 2
    await client.close()


async def test_the_deadline_covers_the_whole_call() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    client = EngineClient(settings(engine_timeout_seconds=0.2), httpx.MockTransport(handler))
    reply = await client.answer("What was revenue?")
    assert reply.outcome == "failed" and reply.engine_ms < 1000
    await client.close()


async def test_warming_reuses_a_recent_connection() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200)

    client = EngineClient(settings(), httpx.MockTransport(handler))
    await client.warm()
    await client.warm()
    assert paths == ["/health/live"]
    await client.close()


async def test_engine_transport_errors_become_a_fixed_phrase() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused: secret-host")

    client = EngineClient(settings(), httpx.MockTransport(handler))
    reply = await client.answer("What was revenue?")
    assert (reply.text, reply.outcome) == (FAILURE_PROMPT, "failed")
    await client.close()


def test_generated_engine_fixtures_satisfy_the_voice_contract() -> None:
    fixtures = json.loads((ROOT / "contracts/answers.json").read_text())
    parsed = [
        EngineAnswer.model_validate(value)
        for key, value in fixtures.items()
        if isinstance(value, dict) and "answer" in value and "abstained" in value
    ]
    assert len(parsed) >= 4
    assert any(item.abstained for item in parsed) and any(not item.abstained for item in parsed)


def test_speakable_keeps_comparisons_decimals_and_abbreviations() -> None:
    text = to_speakable(answer("Operating margin was > 20% and ~5% growth [C1]."), 400).text
    assert text == "Operating margin was more than 20 percent and about 5 percent growth."
    long = "Revenue at Acme Inc. rose to 5 billion in the U.S. market [C1]. It fell later [C1]."
    assert to_speakable(answer(long), 70).text == (
        f"Revenue at Acme Inc. rose to 5 billion in the U.S. market. {MORE_PROMPT}"
    )
    # No sentence end before the limit: never speak "...at Acme Inc." as a full answer.
    assert to_speakable(answer(long), 40).text == TOO_LONG_PROMPT


def test_speakable_never_ends_on_a_month_abbreviation_or_drops_a_leading_comparison() -> None:
    text = "Cash rose to 5 billion as of Dec. 31, 2023, up from 4 billion a year earlier [C1]."
    assert to_speakable(answer(text), 60).text == TOO_LONG_PROMPT
    assert to_speakable(answer("Margins:\n> 20% in Q3 [C1]."), 400).text == (
        "Margins: more than 20 percent in third quarter."
    )
