import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from ledger_voice.config import VoiceSettings
from ledger_voice.engine import (
    ABSTENTION_PROMPT,
    BUSY_PROMPT,
    FAILURE_PROMPT,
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
    text, outcome = to_speakable(answer("Revenue was **USD 120 million** [C1]."), 400)
    assert (text, outcome) == ("Revenue was USD 120 million.", "answered")
    two = "Revenue was 120 million in 2024 [C1]. It was 100 million in 2023 [C2]."
    assert to_speakable(answer(two), 40) == ("Revenue was 120 million in 2024.", "answered")
    assert to_speakable(answer("x" * 100), 40) == (TOO_LONG_PROMPT, "too_long")


def test_abstained_empty_or_wrong_profile_answers_are_never_spoken() -> None:
    assert to_speakable(answer("anything", abstained=True), 400)[0] == ABSTENTION_PROMPT
    assert to_speakable(answer("[C1]"), 400)[0] == ABSTENTION_PROMPT
    # A chat-profile answer skipped the voice bounds; do not read it out.
    assert to_speakable(answer("Long chat answer.", profile="chat"), 400)[0] == ABSTENTION_PROMPT


@pytest.mark.parametrize(
    ("text", "meaningful"),
    [("What was revenue in 2024?", True), ("um", False), ("Thank you.", False), ("a", False)],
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
    assert (await client.answer("q")).text == FAILURE_PROMPT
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
        (httpx.Response(429, text="quota exhausted detail"), BUSY_PROMPT, "busy"),
        (httpx.Response(500, text="audit log down detail"), FAILURE_PROMPT, "failed"),
        (httpx.Response(503, text="upstream outage detail"), FAILURE_PROMPT, "failed"),
        (httpx.ReadTimeout("engine timed out"), FAILURE_PROMPT, "failed"),
        (httpx.ConnectError("connection refused: secret-host"), FAILURE_PROMPT, "failed"),
    ],
)
async def test_engine_unavailable_failures_speak_fixed_phrase_and_request_1013_close(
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
    assert (reply.text, reply.outcome, reply.close_code) == (expected_text, expected_outcome, 1013)
    assert "detail" not in reply.text and "secret-host" not in reply.text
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
    text, _ = to_speakable(answer("Operating margin was > 20% and ~5% growth [C1]."), 400)
    assert text == "Operating margin was more than 20% and about 5% growth."
    long = "Revenue at Acme Inc. rose to 5 billion in the U.S. market [C1]. It fell later [C1]."
    assert to_speakable(answer(long), 70) == (
        "Revenue at Acme Inc. rose to 5 billion in the U.S. market.",
        "answered",
    )
    # No sentence end before the limit: never speak "...at Acme Inc." as a full answer.
    assert to_speakable(answer(long), 40) == (TOO_LONG_PROMPT, "too_long")


def test_speakable_never_ends_on_a_month_abbreviation_or_drops_a_leading_comparison() -> None:
    text = "Cash rose to 5 billion as of Dec. 31, 2023, up from 4 billion a year earlier [C1]."
    assert to_speakable(answer(text), 60) == (TOO_LONG_PROMPT, "too_long")
    assert to_speakable(answer("Margins:\n> 20% in Q3 [C1]."), 400) == (
        "Margins: more than 20% in Q3.",
        "answered",
    )
