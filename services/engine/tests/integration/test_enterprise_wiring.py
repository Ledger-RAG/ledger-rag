"""Opt-in enterprise features wired through the real FastAPI app: quotas, PII boundaries,
the hash-chained audit trail, Prometheus series, TableBoost and CRAG."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ledger_rag.api.app import create_app
from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document
from ledger_rag.generation.providers import make_provider
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.observability.audit import (
    AuditLogger,
    AuditWriteError,
    InMemoryAuditSink,
    verify_audit_chain,
    verify_audit_file,
)
from ledger_rag.orchestration import service as service_module
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.reranking import RerankingRetriever
from ledger_rag.retrieval.table_boost import TableBoost, TableBoostRetriever
from tests.integration.test_api import AUTH
from tests.integration.test_chat_stream import parse_events
from tests.unit.test_core import FakeProvider

HMAC_KEY = "audit-test-key-0123456789abcdef"
EMAIL = "jane.doe@corp.example"
CITED = "Revenue was USD 120 million in 2024 [C1]."


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "demo_token": SecretStr("test-only-token"),
        "planner_rewrite_mode": "deterministic",
    }
    values.update(overrides)
    return Settings(**values)


def seeded_store(*documents: Document) -> MemoryRetriever:
    store = MemoryRetriever()
    for document in documents:
        store.chunks.update({chunk.id: chunk for chunk in chunk_document(document)})
    return store


def audit_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_logger(path: Path) -> AuditLogger:
    from ledger_rag.observability.audit import JsonlFileAuditSink

    return AuditLogger(JsonlFileAuditSink(path, fsync=False), hmac_key=HMAC_KEY.encode())


# --- Token-bucket quotas ------------------------------------------------------------


def test_rate_limit_headers_on_success_and_denial_with_audit(
    tmp_path: Path, document: Document
) -> None:
    path = tmp_path / "audit.jsonl"
    settings = make_settings(rate_limit_per_minute=2)
    app = create_app(
        settings, seeded_store(document), make_provider(settings), audit=file_logger(path)
    )
    with TestClient(app) as client:
        first = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
        second = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
        denied = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
        # Chat and admin quotas are separate buckets.
        admin = client.get("/metrics", headers=AUTH)
    assert first.status_code == second.status_code == 200
    assert first.headers["x-ratelimit-limit"] == "2"
    assert first.headers["x-ratelimit-remaining"] == "1"
    assert second.headers["x-ratelimit-remaining"] == "0"
    assert "x-ratelimit-reset" in first.headers and "retry-after" not in first.headers
    assert denied.status_code == 429
    assert denied.headers["x-ratelimit-remaining"] == "0"
    assert int(denied.headers["retry-after"]) >= 1
    assert admin.status_code == 200 and admin.headers["x-ratelimit-limit"] == "30"
    limited = [e for e in audit_lines(path) if e["event_type"] == "rate_limited"]
    assert len(limited) == 1
    assert limited[0]["outcome"] == "denied"
    assert limited[0]["decisions"] == {"bucket": "chat", "scope": "principal"}
    assert limited[0]["subject"] == "demo-user" and limited[0]["tenant_id"] == "demo"


def test_auth_failures_are_audited_without_credentials(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    app = create_app(make_settings(), MemoryRetriever(), FakeProvider([]), audit=file_logger(path))
    with TestClient(app) as client:
        assert client.post("/v1/query", json={"question": "Revenue"}).status_code == 401
        bad = {"Authorization": "Bearer wrong-secret-value"}
        assert (
            client.post("/v1/query", json={"question": "Revenue"}, headers=bad).status_code == 401
        )
    entries = audit_lines(path)
    assert [e["outcome"] for e in entries] == ["missing_credentials", "invalid_credentials"]
    assert {e["event_type"] for e in entries} == {"auth_failure"}
    assert "wrong-secret-value" not in path.read_text()


# --- PII boundaries -----------------------------------------------------------------


def test_redact_mode_covers_query_ingest_and_response(tmp_path: Path, document: Document) -> None:
    path = tmp_path / "audit.jsonl"
    leaky = document.model_copy(
        update={"id": "doc-leaky", "text": f"Revenue was USD 120 million. Contact {EMAIL}."}
    )
    seeded = seeded_store(document.model_copy(update={"text": f"Revenue was 120. {EMAIL}"}))
    provider = FakeProvider([{"content": f"Revenue was 120 [C1]. Reach {EMAIL}"}])
    app = create_app(make_settings(pii_mode="redact"), seeded, provider, audit=file_logger(path))
    with TestClient(app) as client:
        ingest = client.post(
            "/v1/documents", json={"documents": [leaky.model_dump(mode="json")]}, headers=AUTH
        )
        answer = client.post("/v1/query", json={"question": f"Revenue for {EMAIL}?"}, headers=AUTH)
    assert ingest.status_code == 201
    # Ingress: the model never saw the address in the question. (Evidence comes from the
    # index, which ingestion redacts; this seeded store deliberately bypasses that.)
    prompt = json.loads(provider.messages[0][-1]["content"])
    assert EMAIL not in prompt["question"] and "[REDACTED:EMAIL]" in prompt["question"]
    # Ingest: the stored chunk is already redacted.
    stored = [c.text for c in app.state.runtime.service.retriever.chunks.values()]
    assert any("[REDACTED:EMAIL]" in text for text in stored)
    assert not any(EMAIL in text for text in stored if "Contact" in text)
    # Egress: the answer text carries no address either.
    assert answer.status_code == 200 and EMAIL not in answer.json()["answer"]
    assert "[REDACTED:EMAIL]" in answer.json()["answer"]
    boundaries = {
        e["decisions"]["boundary"] for e in audit_lines(path) if e["event_type"] == "pii_redaction"
    }
    assert boundaries == {"query", "ingest", "response"}
    assert EMAIL not in path.read_text()
    assert all(
        e["pii_counts"] == {"email": 1}
        for e in audit_lines(path)
        if e["event_type"] == "pii_redaction"
    )


def test_block_mode_rejects_query_and_ingest_and_withholds_answers(
    tmp_path: Path, document: Document
) -> None:
    path = tmp_path / "audit.jsonl"
    leaky = document.model_copy(update={"id": "doc-leaky", "text": f"Revenue. Contact {EMAIL}."})
    clean = seeded_store(document)
    seeded = seeded_store(document.model_copy(update={"text": f"Revenue was 120. {EMAIL}"}))
    provider = FakeProvider([{"content": f"Revenue was 120 [C1]. Reach {EMAIL}"}])
    app = create_app(make_settings(pii_mode="block"), seeded, provider, audit=file_logger(path))
    with TestClient(app) as client:
        query = client.post("/v1/query", json={"question": f"Revenue {EMAIL}"}, headers=AUTH)
        stream = client.post(
            "/v1/query/stream", json={"question": f"Revenue {EMAIL}"}, headers=AUTH
        )
        ingest = client.post(
            "/v1/documents", json={"documents": [leaky.model_dump(mode="json")]}, headers=AUTH
        )
        egress = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
    assert query.status_code == stream.status_code == ingest.status_code == 400
    assert EMAIL not in query.text + stream.text + ingest.text
    assert not any(c.document_id == "doc-leaky" for c in seeded.chunks.values())
    assert egress.status_code == 200
    assert egress.json()["abstained"] and EMAIL not in egress.text.replace("[REDACTED", "")
    blocked = [
        (e["decisions"]["boundary"], e["outcome"])
        for e in audit_lines(path)
        if e["event_type"] == "pii_redaction"
    ]
    assert blocked == [
        ("query", "blocked"),
        ("query", "blocked"),
        ("ingest", "blocked"),
        ("response", "blocked"),
    ]
    assert clean.chunks  # sanity: the untouched fixture store was never mutated


def test_pii_off_by_default_leaves_traffic_untouched(document: Document) -> None:
    app = create_app(make_settings(), seeded_store(document), make_provider(make_settings()))
    with TestClient(app) as client:
        response = client.post("/v1/query", json={"question": f"Revenue {EMAIL}"}, headers=AUTH)
    assert response.status_code == 200


# --- Hash-chained audit trail -------------------------------------------------------


def test_audit_chain_verifies_across_query_ingest_acl_and_delete(
    tmp_path: Path, document: Document
) -> None:
    path = tmp_path / "audit.jsonl"
    odd = document.model_copy(update={"id": "Annual Report 2024 (final)"})
    app = create_app(
        make_settings(), MemoryRetriever(), make_provider(make_settings()), audit=file_logger(path)
    )
    with TestClient(app) as client:
        for doc in (document, odd):
            body = {"documents": [doc.model_dump(mode="json")]}
            assert client.post("/v1/documents", json=body, headers=AUTH).status_code == 201
        assert (
            client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH).status_code == 200
        )
        with client.stream(
            "POST", "/v1/query/stream", json={"question": "Revenue"}, headers=AUTH
        ) as stream:
            assert "event: done" in "".join(stream.iter_text())
        patch = client.patch(
            f"/v1/documents/{document.id}/acl", json={"allowed_groups": ["analyst"]}, headers=AUTH
        )
        delete = client.delete(f"/v1/documents/{odd.id}", headers=AUTH)
    assert patch.status_code == delete.status_code == 200
    entries = audit_lines(path)
    assert [e["event_type"] for e in entries] == [
        "document_ingest",
        "document_ingest",
        "query",
        "query",
        "acl_change",
        "document_delete",
    ]
    verified = verify_audit_file(path, hmac_key=HMAC_KEY.encode())
    assert verified.valid and verified.entries == 6
    assert not verify_audit_file(path, hmac_key=b"another-key-0123456789").valid
    # A document id with whitespace is recorded as a hash, never dropped or raised on.
    assert odd.id not in path.read_text()
    assert entries[1]["doc_ids"][0].startswith("sha256-")
    assert entries[0]["doc_ids"] == [document.id]
    query = entries[2]
    assert query["decisions"] == {"profile": "chat", "channel": "rest"}
    assert query["citation_count"] == 2
    assert document.id in query["doc_ids"]
    assert sum(doc.startswith("sha256-") for doc in query["doc_ids"]) == 1
    assert entries[3]["decisions"]["channel"] == "stream"
    # Tampering with any record breaks verification.
    lines = path.read_text().splitlines()
    lines[2] = lines[2].replace('"citation_count":2', '"citation_count":0')
    assert not verify_audit_chain(lines, hmac_key=HMAC_KEY.encode()).valid


class FlakySink(InMemoryAuditSink):
    def __init__(self) -> None:
        super().__init__()
        self.failing = False

    def append(self, line: str) -> None:
        if self.failing:
            raise AuditWriteError("disk full")
        super().append(line)


def test_audit_failure_fails_closed_for_rest_and_stream(document: Document) -> None:
    sink = FlakySink()
    app = create_app(
        make_settings(),
        seeded_store(document),
        make_provider(make_settings()),
        audit=AuditLogger(sink),
    )
    with TestClient(app) as client:
        assert (
            client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH).status_code == 200
        )
        sink.failing = True
        rest = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
        stream = client.post("/v1/query/stream", json={"question": "Revenue"}, headers=AUTH)
        ingest = client.post(
            "/v1/documents", json={"documents": [document.model_dump(mode="json")]}, headers=AUTH
        )
    assert rest.status_code == 500 and rest.json() == {"detail": "Audit log unavailable"}
    assert ingest.status_code == 500 and ingest.json() == {"detail": "Audit log unavailable"}
    # The answer is audited before it is sent, so a failed write yields an error event.
    names = [name for name, _ in parse_events(stream.text)]
    assert "error" in names and "answer" not in names and "done" not in names
    assert (
        "Revenue was USD" not in stream.text.split("event: evidence")[-1].split("event: error")[-1]
    )


# --- Prometheus ---------------------------------------------------------------------


def series(text: str, name: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(name)]


def test_metrics_expose_reranker_latency_and_citation_failures(document: Document) -> None:
    settings = make_settings(reranker_url="http://rerank.test")

    def rerank(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        return httpx.Response(
            200, json=[{"index": i, "score": 1.0 - 0.1 * i} for i in range(len(texts))]
        )

    store = RerankingRetriever(seeded_store(document), settings)
    store.client = httpx.AsyncClient(transport=httpx.MockTransport(rerank))
    provider = FakeProvider([{"content": "Revenue was 120 with no citation marker."}])
    app = create_app(settings, store, provider)
    with TestClient(app) as client:
        answer = client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH)
        text = client.get("/metrics", headers=AUTH).text
    assert answer.json()["abstained"]
    assert 'ledger_reranker_seconds_count{profile="chat"} 1.0' in series(
        text, "ledger_reranker_seconds_count"
    )
    assert series(text, 'ledger_reranker_seconds_bucket{le="0.01",profile="chat"}')
    failures = series(text, "ledger_citation_validation_failures_total")
    assert any('reason="no_citation_marker"' in line for line in failures)


def test_reranker_latency_is_observed_for_failed_calls(document: Document) -> None:
    settings = make_settings(reranker_url="http://rerank.test")
    store = RerankingRetriever(seeded_store(document), settings)
    store.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )
    app = create_app(settings, store, FakeProvider([]))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert (
            client.post("/v1/query", json={"question": "Revenue"}, headers=AUTH).status_code >= 500
        )
        text = client.get("/metrics", headers=AUTH).text
    assert 'ledger_reranker_seconds_count{profile="chat"} 1.0' in text


# --- TableBoost and CRAG ------------------------------------------------------------


def test_table_boost_and_crag_run_for_chat_and_bypass_voice(
    document: Document, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(table_boost_enabled=True, crag_enabled=True)
    crag_calls: list[str] = []
    boost_calls: list[str] = []
    real_crag = service_module.run_crag
    real_rerank: Callable[..., Any] = TableBoost.rerank

    async def spy_crag(state: Any, context: Any) -> Any:
        crag_calls.append(context.query.profile.value)
        assert context.deadline is not None  # the request deadline is propagated
        return await real_crag(state, context)

    def spy_rerank(self: TableBoost, question: str, hits: Any, top_k: int) -> Any:
        boost_calls.append(question)
        return real_rerank(self, question, hits, top_k)

    monkeypatch.setattr(service_module, "run_crag", spy_crag)
    monkeypatch.setattr(TableBoost, "rerank", spy_rerank)
    provider = FakeProvider([{"content": CITED}, {"content": CITED}, {"content": CITED}])
    app = create_app(settings, None, provider)
    with TestClient(app) as client:
        assert isinstance(app.state.runtime.service.retriever, TableBoostRetriever)
        body = {"documents": [document.model_dump(mode="json")]}
        assert client.post("/v1/documents", json=body, headers=AUTH).status_code == 201
        chat = client.post("/v1/query", json={"question": "Revenue in 2024"}, headers=AUTH)
        assert crag_calls == ["chat"] and boost_calls
        used = len(boost_calls)
        voice = client.post(
            "/v1/query", json={"question": "Revenue in 2024", "profile": "voice"}, headers=AUTH
        )
        stream = client.post("/v1/query/stream", json={"question": "Revenue in 2024"}, headers=AUTH)
    assert chat.status_code == 200 and not chat.json()["abstained"]
    assert chat.json()["citations"][0]["document_id"] == document.id
    # Voice never enters CRAG and skips TableBoost unless explicitly enabled for it.
    assert voice.status_code == 200
    assert crag_calls == ["chat", "chat"] and len(boost_calls) == used + 1
    events = parse_events(stream.text)
    assert events[-2][0] == "answer" and not events[-2][1]["abstained"]
    stages = {data["stage"] for name, data in events if name == "activity"}
    assert stages <= {"planning", "retrieval", "generation", "tool", "validation"}


def test_crag_disabled_keeps_the_chat_graph(
    document: Document, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def forbidden(state: Any, context: Any) -> Any:
        raise AssertionError("CRAG must stay opt-in")

    monkeypatch.setattr(service_module, "run_crag", forbidden)
    app = create_app(make_settings(), seeded_store(document), FakeProvider([{"content": CITED}]))
    with TestClient(app) as client:
        response = client.post("/v1/query", json={"question": "Revenue in 2024"}, headers=AUTH)
    assert response.status_code == 200 and not response.json()["abstained"]
