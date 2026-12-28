"""The prompt the model sees and how a completion is read back."""

import json
from datetime import date

import pytest

from ledger_rag.core.models import Citation, HistoryMessage, Profile, QueryRequest
from ledger_rag.generation.evidence import (
    declined,
    evidence_payload,
    generation_messages,
    read_answer,
    system_prompt,
)

TABLE = "{caption}\n\n| | 2024 | 2023 |\n|---|---|---|\n| Net sales | 391,035 | 383,285 |"


def citation(text: str, title: str = "Annual report") -> Citation:
    return Citation(
        id="C1",
        document_id="doc",
        source="urn:test",
        title=title,
        published_at=date(2025, 2, 1),
        quote=text,
    )


@pytest.mark.parametrize(
    ("text", "note"),
    [
        (TABLE.format(caption="(In millions)"), "millions"),
        (TABLE.format(caption="Consolidated statements"), "not stated"),
        ("Revenue was USD 120 million in 2024.", None),
    ],
)
def test_the_model_is_told_the_scale_of_table_amounts(text: str, note: str | None) -> None:
    scale = evidence_payload(citation(text)).get("table_scale")
    assert (scale is None) if note is None else (scale is not None and scale.startswith(note))


def test_prompt_is_two_messages_with_readable_text_and_no_tools_for_voice() -> None:
    query = QueryRequest(
        question="Wie hoch war der Umsatz?",
        history=[HistoryMessage(role="user", content="Größe?")],
    )
    messages = generation_messages(query, [citation("Umsatzerlöse: 5 €, 売上高")])
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Umsatzerlöse: 5 €, 売上高" in messages[1]["content"]  # not \\u-escaped
    payload = json.loads(messages[1]["content"])
    assert list(payload) == ["conversation_history", "question", "profile", "evidence"]
    assert "calculator" in messages[0]["content"]
    voice = system_prompt(Profile.VOICE)
    assert "calculator" not in voice and "search_evidence" not in voice
    assert "two short sentences" in voice and "NO_ANSWER" in voice


@pytest.mark.parametrize(
    "content",
    [
        "NO_ANSWER",
        " no_answer.",
        "**NO_ANSWER**",
        "NO_ANSWER\n\nThe filing covers 2023 only.",
        "The evidence does not state the revenue for Globex [C1].",
        "The provided documents do not contain segment margins for fiscal 2024.",
        "Unfortunately, the supplied evidence is insufficient to answer this question.",
        "Based on the provided evidence, I cannot determine the tax rate.",
        "I'm sorry, but I do not have enough information to answer.",
        "There is no information about dividends [C1]. The evidence doesn't mention buybacks.",
        "None of the documents states the backlog.",
    ],
)
def test_declining_is_recognized(content: str) -> None:
    assert declined(content)
    assert read_answer(content, [citation("x")]) == ""


@pytest.mark.parametrize(
    "content",
    [
        "The company does not hedge foreign currency risk [C1].",
        "Revenue was USD 120 million [C1]. The evidence does not state the 2023 figure.",
        "The evidence does not state net income, but revenue was USD 120 million [C1].",
        "No, Acme did not pay a dividend in 2024 [C1].",
        "The information is not audited [C1].",
        "The sources of revenue are not disclosed by segment [C1].",
        "",
    ],
)
def test_disclosed_negatives_and_partial_answers_are_answers(content: str) -> None:
    assert not declined(content)
    assert read_answer(content, [citation("x")]) == content


def test_read_answer_normalizes_markers_and_rejects_non_text() -> None:
    assert read_answer("Revenue was 5 (c1).", [citation("x")]) == "Revenue was 5 [C1]."
    assert read_answer(None, []) == ""
    with pytest.raises(ValueError, match="invalid content"):
        read_answer({"private": "reasoning"}, [])
