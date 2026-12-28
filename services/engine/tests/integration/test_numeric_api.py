"""Calculated answers through the real FastAPI app: same screening, audit and metrics."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ledger_rag.api.app import create_app
from ledger_rag.core.models import Document
from tests.integration.test_api import AUTH
from tests.integration.test_chat_stream import parse_events
from tests.integration.test_enterprise_wiring import (
    audit_lines,
    file_logger,
    make_settings,
    seeded_store,
)
from tests.unit.test_numeric_route import Script

QUESTION = "By what percent did revenue grow from 2023 to 2024?"
GROWTH = "FACTS:\n- revenue\nPROGRAM: (120 - 100) / 100"
ANSWER = "Revenue increased by 20%, from USD 100 million in 2023 to USD 120 million in 2024 [C1]."


@pytest.fixture
def filing(document: Document) -> Document:
    text = "Revenue was USD 120 million in 2024. Revenue was USD 100 million in 2023."
    return document.model_copy(update={"text": text})


def client(document: Document, provider: Script, path: Path, **overrides: Any) -> TestClient:
    settings = make_settings(
        provider="openai",
        llm_model="test",
        llm_base_url="https://llm.example/v1",
        llm_api_key="test",
        **overrides,
    )
    return TestClient(
        create_app(settings, seeded_store(document), provider, audit=file_logger(path))
    )


@pytest.mark.parametrize("profile,samples", [("chat", 3), ("voice", 1)])
def test_query_returns_the_calculated_answer(
    filing: Document, tmp_path: Path, profile: str, samples: int
) -> None:
    path = tmp_path / "audit.jsonl"
    provider = Script([GROWTH] * samples)
    with client(filing, provider, path) as api:
        response = api.post(
            "/v1/query", json={"question": QUESTION, "profile": profile}, headers=AUTH
        )
        metrics = api.get("/metrics", headers=AUTH).text
    body = response.json()
    assert response.status_code == 200 and body["answer"] == ANSWER
    assert body["calculation"]["steps"][-1]["op"] == "percent_change"
    assert body["verification"]["status"] == "verified"
    assert f'ledger_solver_outcomes_total{{outcome="answered",profile="{profile}"}}' in metrics
    assert (len(provider.solver_calls), provider.plain_calls) == (samples, 0)
    events = audit_lines(path)
    assert any(event["event_type"] == "query" for event in events)
    assert QUESTION not in json.dumps(events) and "120" not in json.dumps(events)


def test_stream_sends_the_evidence_and_then_the_calculated_answer(
    filing: Document, tmp_path: Path
) -> None:
    with client(filing, Script([GROWTH] * 3), tmp_path / "audit.jsonl") as api:
        response = api.post("/v1/query/stream", json={"question": QUESTION}, headers=AUTH)
    events = parse_events(response.text)
    names = [name for name, _ in events]
    assert names.index("evidence") < names.index("answer") and names[-1] == "done"
    assert dict(events)["answer"]["answer"] == ANSWER


@pytest.mark.parametrize("mode,abstained", [("redact", False), ("block", True)])
def test_a_calculated_answer_is_screened_for_personal_data(
    filing: Document, tmp_path: Path, mode: str, abstained: bool
) -> None:
    personal = filing.model_copy(update={"text": f"{filing.text} Contact: jane.roe@example.com."})
    path = tmp_path / "audit.jsonl"
    with client(personal, Script([GROWTH] * 3), path, pii_mode=mode) as api:
        response = api.post("/v1/query", json={"question": QUESTION}, headers=AUTH)
    assert "jane.roe" not in response.text
    assert response.json()["abstained"] is abstained
    assert any(event["event_type"] == "pii_redaction" for event in audit_lines(path))


def test_a_company_example_file_is_checked_when_the_service_starts(
    filing: Document, tmp_path: Path
) -> None:
    path = tmp_path / "examples.jsonl"
    path.write_text("not json")
    app = client(filing, Script(), tmp_path / "audit.jsonl", solver_exemplars_path=path)
    with pytest.raises(ValueError, match="line 1"), app:
        pass
