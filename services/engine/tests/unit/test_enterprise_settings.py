"""Opt-in enterprise settings, shared citation errors and ANN wiring (legacy stays untouched)."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError
from qdrant_client import models

from ledger_rag.core.config import Settings
from ledger_rag.core.models import MAX_ANSWER_CHARS, Citation, Principal, QueryRequest
from ledger_rag.generation.evidence import (
    CITATION_VALIDATION_FAILURES,
    citation_errors,
    validate_citations,
)
from ledger_rag.retrieval.ann import ann_identity, get_profile
from ledger_rag.retrieval.memory import MemoryRetriever, make_retriever
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError
from ledger_rag.retrieval.reranking import RerankingRetriever
from ledger_rag.retrieval.table_boost import TableBoostRetriever
from ledger_rag.security.boundary import audit_doc_ids
from tests.unit.test_qdrant_store import store


def make(**overrides: Any) -> Settings:
    return Settings(demo_token=SecretStr("test-only-token"), **overrides)


def test_defaults_are_backward_compatible() -> None:
    settings = make()
    assert settings.pii_mode == "off" and settings.audit_log_path is None
    assert not settings.table_boost_enabled and not settings.crag_enabled
    assert settings.qdrant_ann_strategy == "legacy"
    assert settings.rate_limit_per_minute == 60


@pytest.mark.parametrize(
    "overrides",
    [
        {"audit_hmac_key": SecretStr("short")},
        {"pii_kinds": ["ssn", "passport"]},
        {"qdrant_ann_strategy": "binary_oversample_rescore", "embedding_dimensions": 512},
        {"qdrant_ann_strategy": "exact_small", "qdrant_disable_global_graph": True},
        {"qdrant_disable_global_graph": True},
        {"qdrant_ann_strategy": "hnsw_balanced", "qdrant_quantization": "scalar"},
        {
            "table_boost_enabled": True,
            "reranker_url": "http://r.test",
            "table_boost_candidates": 50,
        },
    ],
)
def test_invalid_combinations_fail_at_startup(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make(**overrides)


def test_valid_enterprise_settings_load_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("LEDGER_PII_KINDS", '["ssn","email"]')
    monkeypatch.setenv("LEDGER_AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("LEDGER_AUDIT_HMAC_KEY", "k" * 32)
    monkeypatch.setenv("LEDGER_QDRANT_ANN_STRATEGY", "hnsw_high_recall")
    settings = make()
    assert settings.pii_kinds == ["ssn", "email"]
    assert settings.audit_log_path == tmp_path / "audit.jsonl"
    assert settings.qdrant_ann_strategy == "hnsw_high_recall"


def test_citation_errors_are_shared_and_bounded_by_the_model_limit() -> None:
    cites = [
        Citation(
            id="C1",
            document_id="d",
            source="s",
            title="t",
            published_at="2025-01-01",  # type: ignore[arg-type]
            quote="q",
        )
    ]
    long = "x [C1]" + "y" * MAX_ANSWER_CHARS
    assert citation_errors(long, cites) == ["answer_too_long"]
    assert citation_errors("a [C1]\n\nb", cites) == ["uncited_paragraph"]
    before = CITATION_VALIDATION_FAILURES.labels("no_citation_marker")._value.get()
    assert validate_citations("no marker", cites) == ("", [])
    assert CITATION_VALIDATION_FAILURES.labels("no_citation_marker")._value.get() == before + 1
    assert validate_citations("ok [C1]", cites)[0] == "ok [C1]"


def test_audit_doc_ids_normalize_dedupe_and_cap() -> None:
    ids = audit_doc_ids(["a", "a", "has space", "x" * 300, "token@example.com"])
    assert ids[0] == "a" and len(ids) == 4
    assert all(" " not in value and len(value) <= 256 for value in ids)
    assert len(audit_doc_ids(f"doc-{n}" for n in range(500))) == 200


def test_make_retriever_composes_table_boost_outermost() -> None:
    plain = make_retriever(make())
    assert isinstance(plain, MemoryRetriever)
    boosted = make_retriever(
        make(table_boost_enabled=True, reranker_url="http://r.test", table_boost_candidates=10)
    )
    assert isinstance(boosted, TableBoostRetriever)
    assert isinstance(boosted.inner, RerankingRetriever)
    assert boosted.candidates == 10 and not boosted.apply_to_voice


async def test_ann_strategy_provisions_and_checks_ann_identity() -> None:
    retriever, client, _ = await store(qdrant_ann_strategy="hnsw_balanced")
    profile = get_profile("hnsw_balanced")
    assert ann_identity(profile, 32).items() <= retriever._identity.items()
    await retriever._create_collection()
    created = client.create_collection.call_args.kwargs
    dense = created["vectors_config"]["dense"]
    assert dense.hnsw_config.payload_m == 16 and dense.hnsw_config.m == 16
    # Existing legacy-shaped collection: fail closed, never rewritten.
    with pytest.raises(RetrievalError):
        await retriever._ensure_collection(create=False)
    client.update_collection.assert_not_called()
    await retriever.close()


async def test_ann_search_uses_tenant_scoped_prefetch_and_parameterized_rrf() -> None:
    retriever, client, _ = await store(qdrant_ann_strategy="hnsw_balanced")
    profile = get_profile("hnsw_balanced")
    expected = retriever._ann_params
    assert expected is not None
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": expected},
                sparse_vectors={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            ),
            metadata=dict(retriever._identity),
            quantization_config=None,
        )
    )
    principal = Principal(subject="u", tenant_id="tenant", roles=["reader"], groups=[])
    await retriever.search(QueryRequest(question="revenue"), principal)
    call = client.query_points.call_args.kwargs
    assert isinstance(call["query"], models.RrfQuery) and call["query"].rrf.k == 2
    dense_prefetch = call["prefetch"][0]
    assert dense_prefetch.params.hnsw_ef == profile.hnsw_ef
    await retriever.close()


async def test_legacy_search_is_unchanged() -> None:
    retriever, client, _ = await store()
    assert isinstance(retriever, QdrantRetriever) and retriever._ann_profile is None
    assert "ledger_ann_strategy" not in retriever._identity
    principal = Principal(subject="u", tenant_id="tenant", roles=["reader"], groups=[])
    await retriever.search(QueryRequest(question="revenue"), principal)
    query = client.query_points.call_args.kwargs["query"]
    # k=2 without weights is what Qdrant does for a plain "rrf" query.
    assert query == models.RrfQuery(rrf=models.Rrf(k=2))
    await retriever.close()


async def test_fusion_settings_reach_the_query() -> None:
    retriever, client, _ = await store(qdrant_rrf_k=10, qdrant_dense_weight=3)
    principal = Principal(subject="u", tenant_id="tenant", roles=["reader"], groups=[])
    await retriever.search(QueryRequest(question="revenue"), principal)
    call = client.query_points.call_args.kwargs
    assert [branch.using for branch in call["prefetch"]] == ["dense", "sparse"]
    assert call["query"] == models.RrfQuery(rrf=models.Rrf(k=10, weights=[3.0, 1.0]))
    await retriever.close()
