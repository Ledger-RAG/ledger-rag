"""Regressions for the API edge: strict requests, error mapping, streams, slots, audit."""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
import structlog
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.types import Message
from structlog.testing import capture_logs

from ledger_rag.api.app import create_app
from ledger_rag.core.config import Settings, get_settings, unknown_env_names
from ledger_rag.core.models import Chunk, Document, Hit, Principal, QueryRequest
from ledger_rag.generation.providers import make_provider
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.observability.audit import AuditLogger, InMemoryAuditSink, verify_audit_file
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.qdrant import RetrievalError
from ledger_rag.security.auth import Authenticator
from tests.integration.test_api import AUTH

QUESTION = {"question": "Revenue"}


def make_settings(**overrides: Any) -> Settings:
    return Settings(demo_token=SecretStr("test-only-token"), **overrides)


def seeded(document: Document) -> MemoryRetriever:
    store = MemoryRetriever()
    store.chunks = {chunk.id: chunk for chunk in chunk_document(document)}
    return store


def client_for(store: Any = None, provider: Any = None, **overrides: Any) -> TestClient:
    settings = make_settings(**overrides)
    return TestClient(
        create_app(settings, store or MemoryRetriever(), provider or make_provider(settings))
    )


def body(document: Document, **extra: Any) -> dict[str, Any]:
    return {"documents": [{**document.model_dump(mode="json"), **extra}]}


def metric(client: TestClient, prefix: str) -> list[str]:
    text = client.get("/metrics", headers=AUTH).text
    return [line for line in text.splitlines() if line.startswith(prefix)]


# --- strict requests ---------------------------------------------------------------------


def test_unknown_request_fields_are_rejected(document: Document) -> None:
    with client_for() as client:
        typo = body(document, allowed_group=["board-only"])
        assert client.post("/v1/documents", json=typo, headers=AUTH).status_code == 422
        wrapper = {**body(document), "tenant": "demo"}
        assert client.post("/v1/documents", json=wrapper, headers=AUTH).status_code == 422
        for path in ("/v1/query", "/v1/query/stream"):
            response = client.post(path, json={**QUESTION, "asOf": "2020-01-01"}, headers=AUTH)
            assert response.status_code == 422
        empty_group = body(document, allowed_groups=[""])
        assert client.post("/v1/documents", json=empty_group, headers=AUTH).status_code == 422
    with pytest.raises(ValueError, match="allowed_group"):
        Document.model_validate_json(json.dumps(typo["documents"][0]))


def test_normalized_corpus_records_still_load_as_documents(document: Document) -> None:
    record = {
        **document.model_dump(mode="json"),
        "dataset": "tatqa",
        "company": "Acme",
        "fiscal_year": 2024,
        "units": [],
    }
    assert Document.model_validate_json(json.dumps(record)) == document


@pytest.mark.parametrize(
    "document_id", ["ADI/2009/page_49.pdf-1", "a b 100%", "folder/acl", "x/y/acl/"]
)
def test_ids_with_slashes_can_be_reaccessed_and_deleted(
    document: Document, document_id: str
) -> None:
    from urllib.parse import quote

    with client_for() as client:
        assert (
            client.post(
                "/v1/documents", json=body(document, id=document_id), headers=AUTH
            ).status_code
            == 201
        )
        url = f"/v1/documents/{quote(document_id, safe='')}"
        patched = client.patch(f"{url}/acl", json={"allowed_groups": ["board"]}, headers=AUTH)
        assert patched.status_code == 200, patched.text
        assert client.delete(url, headers=AUTH).status_code == 200


# --- error mapping ------------------------------------------------------------------------


def openai_client(document: Document, handler: Any) -> TestClient:
    settings = make_settings(
        provider="openai",
        llm_model="private",
        llm_base_url="http://llm.test/v1",
        upstream_max_retries=0,
        planner_enabled=False,
    )
    provider = make_provider(settings)
    provider._client = httpx.AsyncClient(  # type: ignore[attr-defined]
        transport=httpx.MockTransport(handler)
    )
    return TestClient(create_app(settings, seeded(document), provider))


@pytest.mark.parametrize(
    ("upstream", "status", "code", "retry"),
    [
        (httpx.Response(429), 503, "rate_limited", "5"),
        (httpx.Response(503), 503, "upstream_unavailable", "5"),
        (httpx.Response(401), 502, "upstream_error", None),
        (httpx.Response(200, content=b"PRIVATE-BODY"), 502, "upstream_error", None),
    ],
)
def test_provider_failures_are_sanitized_for_rest_and_stream(
    document: Document, upstream: httpx.Response, status: int, code: str, retry: str | None
) -> None:
    with openai_client(document, lambda request: upstream) as client:
        response = client.post("/v1/query", json=QUESTION, headers=AUTH)
        assert response.status_code == status
        assert response.headers.get("retry-after") == retry
        assert response.headers["x-request-id"]
        assert "PRIVATE" not in response.text
        stream = client.post("/v1/query/stream", json=QUESTION, headers=AUTH)
        error = json.loads(stream.text.split("event: error\ndata: ")[1].strip())
        assert error["code"] == code
        assert error["request_id"] == stream.headers["x-request-id"]
        assert metric(client, "ledger_stream_outcomes_total") == [
            f'ledger_stream_outcomes_total{{outcome="{code}"}} 1.0'
        ]


class BrokenStore(MemoryRetriever):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
        raise self.error


def test_retrieval_failure_is_503() -> None:
    with client_for(BrokenStore(RetrievalError("Embedding endpoint failure"))) as client:
        response = client.post("/v1/query", json=QUESTION, headers=AUTH)
    assert response.status_code == 503
    assert response.headers["x-request-id"]


def test_unexpected_errors_keep_their_message_out_of_every_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = BrokenStore(RuntimeError("PRIVATE-UPSTREAM-BODY acme q3 forecast"))
    caplog.set_level(logging.DEBUG)
    with client_for(store) as client:
        # TestClient re-raises whatever escapes the app, exactly what uvicorn would print.
        with capture_logs() as logs:
            response = client.post("/v1/query", json=QUESTION, headers=AUTH)
        assert response.status_code == 500
        assert response.headers["x-request-id"]
        assert response.headers["cache-control"] == "no-store"
        assert any('status="500"' in line for line in metric(client, "ledger_http_requests"))
    assert "PRIVATE" not in caplog.text + str(logs) + response.text


def test_stream_at_capacity_is_a_real_503_and_releases_slots(document: Document) -> None:
    with client_for(seeded(document), max_concurrent_queries=1) as client:
        state = client.app.state.runtime  # type: ignore[attr-defined]
        assert client.post("/v1/query/stream", json=QUESTION, headers=AUTH).status_code == 200
        assert not state.slots.locked()
        asyncio.run(state.slots.acquire())
        busy = client.post("/v1/query/stream", json=QUESTION, headers=AUTH)
        assert busy.status_code == 503
        assert busy.headers["retry-after"] == "1"
        # Voice has its own reserved slots, so busy chat does not hang up on callers.
        voice = {**QUESTION, "profile": "voice"}
        assert client.post("/v1/query", json=voice, headers=AUTH).status_code == 200
        assert client.post("/v1/query/stream", json=voice, headers=AUTH).status_code == 200
        assert metric(client, "ledger_stream_outcomes_total") == [
            'ledger_stream_outcomes_total{outcome="answered"} 2.0'
        ]


def test_voice_queries_spend_the_voice_quota(document: Document) -> None:
    voice = {**QUESTION, "profile": "voice"}
    with client_for(
        seeded(document), rate_limit_per_minute=1, rate_limit_voice_principal_per_minute=3
    ) as client:
        codes = [client.post("/v1/query", json=voice, headers=AUTH).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 200
        assert client.post("/v1/query/stream", json=QUESTION, headers=AUTH).status_code == 429
    assert Settings(demo_token=SecretStr("test-only-token")).max_concurrent_voice_queries == 8


def test_reserved_phone_capacity_needs_the_voice_role(document: Document) -> None:
    voice = {**QUESTION, "profile": "voice"}
    with client_for(seeded(document), rate_limit_per_minute=2, max_concurrent_queries=1) as client:
        state = client.app.state.runtime  # type: ignore[attr-defined]
        reader = Principal(
            subject="reader", tenant_id="demo", roles=["reader"], groups=["analysts"]
        )

        async def authenticate(_authorization: str | None) -> Principal:
            return reader

        state.auth.authenticate = authenticate
        assert client.post("/v1/query", json=voice, headers=AUTH).status_code == 200
        asyncio.run(state.slots.acquire())  # Chat is full: a plain reader gets no phone slot.
        assert client.post("/v1/query", json=voice, headers=AUTH).status_code == 503
        assert client.post("/v1/query", json=voice, headers=AUTH).status_code == 429


class SlowModel:
    model = "slow"

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        self.started.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return {"content": "late"}

    async def close(self) -> None:
        pass


async def test_disconnect_cancels_the_query_and_frees_its_slot(document: Document) -> None:
    model = SlowModel()
    app = create_app(make_settings(planner_enabled=False), seeded(document), model)
    payload = json.dumps({**QUESTION, "profile": "voice"}).encode()
    sent: list[Message] = []
    first = True

    async def receive() -> Message:
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": payload, "more_body": False}
        await model.started.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/query",
        "raw_path": b"/v1/query",
        "query_string": b"",
        "headers": [
            (b"authorization", b"Bearer test-only-token"),
            (b"content-type", b"application/json"),
        ],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    async with app.router.lifespan_context(app):
        started = time.monotonic()
        await app(scope, receive, send)
        assert time.monotonic() - started < 2
        assert model.cancelled
        assert app.state.runtime.voice_slots._value == 8
    assert sent[0]["status"] == 499


# --- ingest deadline and mutation audit ----------------------------------------------------


class WriteStore(MemoryRetriever):
    def __init__(self, delay: float = 0, error: Exception | None = None) -> None:
        super().__init__()
        self.delay = delay
        self.error = error

    async def upsert(self, chunks: list[Chunk]) -> None:
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        await super().upsert(chunks)

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        if self.error:
            raise self.error
        return await super().delete_document(tenant_id, document_id)

    async def update_document_acl(
        self, tenant_id: str, document_id: str, allowed_groups: list[str]
    ) -> int:
        if self.error:
            raise self.error
        return await super().update_document_acl(tenant_id, document_id, allowed_groups)


def test_ingest_uses_its_own_deadline(document: Document) -> None:
    with client_for(WriteStore(delay=0.2), query_deadline_seconds=0.05) as client:
        assert client.post("/v1/documents", json=body(document), headers=AUTH).status_code == 201


def outcomes(sink: InMemoryAuditSink) -> list[tuple[str, str]]:
    return [(e["event_type"], e["outcome"]) for e in map(json.loads, sink.lines)]


def test_every_failed_mutation_records_an_outcome(document: Document) -> None:
    sink = InMemoryAuditSink()
    store = WriteStore(error=RetrievalError("down"))
    settings = make_settings(ingest_deadline_seconds=0.05)
    app = create_app(settings, store, make_provider(settings), audit=AuditLogger(sink))
    with TestClient(app) as client:
        client.post("/v1/documents", json=body(document), headers=AUTH)
        client.delete("/v1/documents/doc-1", headers=AUTH)
        client.patch("/v1/documents/doc-1/acl", json={"allowed_groups": []}, headers=AUTH)
        store.error, store.delay = None, 0.2
        assert client.post("/v1/documents", json=body(document), headers=AUTH).status_code == 504
    assert outcomes(sink) == [
        ("document_ingest", "pending"),
        ("document_ingest", "failed"),
        ("document_delete", "pending"),
        ("document_delete", "failed"),
        ("acl_change", "pending"),
        ("acl_change", "failed"),
        ("document_ingest", "pending"),
        ("document_ingest", "timeout"),
    ]


def test_capacity_rejection_writes_no_pending_record(document: Document) -> None:
    sink = InMemoryAuditSink()
    settings = make_settings(max_concurrent_queries=1)
    app = create_app(settings, MemoryRetriever(), make_provider(settings), audit=AuditLogger(sink))
    with TestClient(app) as client:
        asyncio.run(app.state.runtime.slots.acquire())
        assert client.post("/v1/documents", json=body(document), headers=AUTH).status_code == 503
    assert sink.lines == []


# --- audit durability ----------------------------------------------------------------------


def test_short_write_and_torn_tail_do_not_stop_the_service(
    tmp_path: Path, document: Document, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    path = tmp_path / "audit.jsonl"
    real_write = os.write
    with client_for(seeded(document), audit_log_path=path) as client:
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 200
        monkeypatch.setattr(os, "write", lambda fd, data: real_write(fd, data[:10]))
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 500
        monkeypatch.setattr(os, "write", real_write)
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 200
        assert verify_audit_file(path).valid
        # A crash mid-write leaves an unterminated line behind.
        with path.open("ab") as handle:
            handle.write(b'{"seq": 9, "torn')
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 200
    assert verify_audit_file(path).valid
    assert (tmp_path / "audit.jsonl.torn").read_bytes() == b'{"seq": 9, "torn\n'
    assert '"audit_recovery"' in path.read_text()
    # A restart over a torn file also succeeds.
    with path.open("ab") as handle:
        handle.write(b"{")
    with client_for(seeded(document), audit_log_path=path) as client:
        assert client.post("/v1/query", json=QUESTION, headers=AUTH).status_code == 200
    assert verify_audit_file(path).valid


def test_readiness_reports_an_unusable_audit_log(tmp_path: Path) -> None:
    from ledger_rag.observability.audit import main

    path = tmp_path / "audit.jsonl"
    with client_for(audit_log_path=path) as client:
        assert client.get("/health/ready").status_code == 200
        path.write_text("corrupt\n")
        assert client.get("/health/ready").status_code == 503
    assert main(["verify", str(path)]) == 1


# --- identity and configuration ------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim_settings", "claims", "expected"),
    [
        (
            {"oidc_tenant_claim": "tid"},
            {"tid": "acme", "roles": ["reader"], "groups": ["g"]},
            ("acme", ["reader"], ["g"]),
        ),
        (
            {"oidc_roles_claim": "realm_access.roles", "oidc_default_tenant": "solo"},
            {"realm_access": {"roles": ["reader"]}},
            ("solo", ["reader"], []),
        ),
        (
            {"oidc_tenant_claim": "https://acme.test/tenant"},
            {"https://acme.test/tenant": "acme"},
            ("acme", [], []),
        ),
        ({}, {"tid": "acme"}, None),
    ],
)
async def test_oidc_claim_names_are_configurable(
    claim_settings: dict[str, str],
    claims: dict[str, Any],
    expected: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Apps in earlier tests make structlog cache loggers; capture a fresh one.
    monkeypatch.setattr("ledger_rag.security.auth.logger", structlog.get_logger())
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    settings = make_settings(
        auth_mode="oidc",
        oidc_issuer="https://issuer.test",
        oidc_audience="ledger",
        oidc_jwks_url="https://issuer.test/jwks",
        **claim_settings,
    )
    auth = Authenticator(settings)

    class Key:
        def __init__(self) -> None:
            self.key = key.public_key()

    assert auth.jwks is not None
    auth.jwks.get_signing_key_from_jwt = lambda token: Key()  # type: ignore[method-assign,assignment,return-value]
    now = int(time.time())
    base = {"sub": "u", "iss": "https://issuer.test", "aud": "ledger", "iat": now, "exp": now + 60}
    token = jwt.encode(base | claims, key, algorithm="RS256")
    if expected is None:
        with capture_logs() as logs, pytest.raises(Exception, match="401"):
            await auth.authenticate(f"Bearer {token}")
        assert logs[0]["claim"] == "tenant_id"
        return
    principal = await auth.authenticate(f"Bearer {token}")
    assert (principal.tenant_id, principal.roles, principal.groups) == expected
    wrong = jwt.encode(base | claims | {"aud": "other"}, key, algorithm="RS256")
    with capture_logs() as logs, pytest.raises(Exception, match="401"):
        await auth.authenticate(f"Bearer {wrong}")
    assert (logs[0]["event"], logs[0]["claim"]) == ("oidc_token_rejected", "aud")


async def test_demo_identity_is_configurable() -> None:
    auth = Authenticator(make_settings(demo_tenant="acme", demo_groups=["board"]))
    principal = await auth.authenticate("Bearer test-only-token")
    assert (principal.tenant_id, principal.groups) == ("acme", ["board"])


def test_no_endpoint_or_contact_is_assumed() -> None:
    settings = make_settings()
    assert settings.embedding_base_url == "" == settings.llm_base_url
    assert settings.sec_user_agent == ""
    with pytest.raises(ValueError, match="LEDGER_EMBEDDING_BASE_URL"):
        make_settings(retrieval_backend="qdrant")
    with pytest.raises(ValueError, match="LEDGER_LLM_BASE_URL"):
        make_settings(provider="openai", llm_model="m")
    with pytest.raises(ValueError, match="LEDGER_SEC_USER_AGENT"):
        make_settings(external_data_enabled=True)
    # Keyless local servers are accepted outside production.
    make_settings(provider="openai", llm_model="m", llm_base_url="http://localhost:8000/v1")
    make_settings(retrieval_backend="qdrant", embedding_base_url="http://localhost:8080/v1")


def test_misspelled_settings_are_reported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    names = ["LEDGER_PII_MOD", "LEDGER_VOICE_ENGINE_URL", "LEDGER_PII_MODE", "PATH"]
    assert unknown_env_names(names) == [("LEDGER_PII_MOD", "LEDGER_PII_MODE")]
    # Kubernetes service links look like settings but are not typos.
    links = [
        "LEDGER_RERANKER_PORT",
        "LEDGER_RERANKER_PORT_8080_TCP",
        "LEDGER_RERANKER_SERVICE_HOST",
    ]
    assert unknown_env_names(links) == [(name, None) for name in links]
    monkeypatch.setenv("LEDGER_DEMO_TOKEN", "test-only-token")
    monkeypatch.setenv("LEDGER_PII_MOD", "block")
    get_settings.cache_clear()
    try:
        get_settings()
        assert "did you mean LEDGER_PII_MODE" in caplog.text
        for name, value in {
            "ENVIRONMENT": "production",
            "AUTH_MODE": "oidc",
            "OIDC_ISSUER": "https://i.test",
            "OIDC_AUDIENCE": "a",
            "OIDC_JWKS_URL": "https://i.test/j",
            "RETRIEVAL_BACKEND": "qdrant",
            "EMBEDDING_BASE_URL": "https://e.test/v1",
            "EMBEDDING_API_KEY": "k",
            "PROVIDER": "openai",
            "LLM_BASE_URL": "https://l.test/v1",
            "LLM_MODEL": "m",
            "LLM_API_KEY": "k",
            "STT_BASE_URL": "https://s.test/v1",
            "TTS_BASE_URL": "https://t.test/v1",
        }.items():
            monkeypatch.setenv(f"LEDGER_{name}", value)
        get_settings.cache_clear()
        with pytest.raises(ValueError, match="LEDGER_PII_MODE"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_alerts_and_dashboards_only_name_metrics_the_engine_emits(document: Document) -> None:
    import re

    from prometheus_client import CollectorRegistry

    from ledger_rag.observability.telemetry import Metrics
    from ledger_rag.retrieval.reranking import RerankingRetriever
    from ledger_rag.voice.metrics import VoiceMetrics

    metrics = Metrics()
    voice = CollectorRegistry()
    VoiceMetrics(voice)
    reranking = make_settings(reranker_url="http://rerank.test", reranker_api_key=SecretStr("k"))
    for collector in RerankingRetriever(MemoryRetriever(), reranking).collectors():
        metrics.registry.register(collector)
    emitted = {family.name for r in (metrics.registry, voice) for family in r.collect()}
    emitted.add("ledger_qdrant_rejected_points")  # registered by the Qdrant store
    observability = Path(__file__).resolve().parents[4] / "deploy" / "observability"
    files = [*observability.glob("alerts/*.yml"), *observability.glob("dashboards/*.json")]
    named = {name for f in files for name in re.findall(r"ledger_[a-z_]+", f.read_text())}
    families = {re.sub(r"_(total|bucket|count|sum)$", "", name) for name in named}
    assert families - emitted == set()
    assert not any("needs ledger_" in f.read_text() for f in files)
