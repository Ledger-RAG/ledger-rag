import asyncio
import json
from collections.abc import Callable
from datetime import date
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import AsyncMock
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from structlog.testing import capture_logs

from ledger_rag.core.config import Quantization, Settings
from ledger_rag.core.models import Chunk, Principal, QueryRequest
from ledger_rag.retrieval.qdrant import (
    PAYLOAD_INDEXES,
    PENDING_KEY,
    QdrantRetriever,
    RetrievalError,
    _sparse,
)


def chunk(chunk_id: str = "tenant/doc/0", **updates: Any) -> Chunk:
    values: dict[str, Any] = {
        "id": chunk_id,
        "document_id": "doc",
        "tenant_id": "tenant",
        "title": "Results",
        "text": "Revenue increased.",
        "parent_text": "Revenue increased.",
        "source": "https://example.test/report",
        "published_at": date(2024, 1, 1),
        "allowed_groups": [],
        "ordinal": 0,
        "content_hash": "hash",
    }
    values.update(updates)
    return Chunk(**values)


async def store(**overrides: Any) -> tuple[QdrantRetriever, AsyncMock, list[httpx.Request]]:
    settings = Settings(
        demo_token=SecretStr("demo-test-token"),
        retrieval_backend="qdrant",
        embedding_api_key=SecretStr("embedding-secret"),
        embedding_dimensions=32,
        embedding_model="test-embedding",
        embedding_base_url="https://embedding.test/v1/",
        **overrides,
    )
    retriever = QdrantRetriever(settings)
    await retriever._client.close()
    client = AsyncMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": models.VectorParams(size=32, distance=models.Distance.COSINE)},
                sparse_vectors={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            ),
            metadata=dict(retriever._identity),
            quantization_config=None,
        ),
        payload_schema=dict.fromkeys(PAYLOAD_INDEXES),
    )

    # Writes compare what is stored, so these calls reach a real in-memory collection.
    memory = AsyncQdrantClient(":memory:")
    await memory.create_collection(
        settings.qdrant_collection,
        vectors_config={"dense": models.VectorParams(size=32, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    for name in ("upsert", "scroll", "count", "set_payload", "delete_payload", "delete"):
        getattr(client, name).side_effect = getattr(memory, name)
    client.retrieve.return_value = []
    client.query_points.return_value = SimpleNamespace(points=[])
    retriever._client = client
    await retriever._embedding_client.aclose()
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-embedding",
                "data": [{"index": i, "embedding": [1.0] * 32} for i in range(len(body["input"]))],
            },
        )

    retriever._embedding_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return retriever, client, requests


async def test_upsert_metadata_uuid_and_tenant_scoped_stale_delete() -> None:
    retriever, client, requests = await store()
    chunks = [chunk(), chunk("tenant/doc/1", ordinal=1)]
    await retriever.upsert(chunks)
    client.delete.assert_not_called()  # there was nothing to replace
    points = client.upsert.call_args.kwargs["points"]
    assert points[0].id == str(uuid5(NAMESPACE_URL, chunks[0].id))
    assert points[0].payload["published_at"] == "2024-01-01"
    assert points[0].payload["published_day"] == date(2024, 1, 1).toordinal()
    assert points[0].payload["parent_text"] == chunks[0].parent_text
    assert points[0].vector["dense"] == [1.0] * 32
    assert points[0].vector["sparse"].indices
    assert client.upsert.call_args.kwargs["wait"] is True
    assert str(requests[0].url) == "https://embedding.test/v1/embeddings"
    assert requests[0].headers["authorization"] == "Bearer embedding-secret"
    assert "dimensions" not in json.loads(requests[0].content)
    await retriever.upsert(chunks)
    assert client.upsert.call_args.kwargs["points"][0].id == points[0].id
    document, replaced = client.delete.call_args.kwargs["points_selector"].filter.must
    assert [condition.match.value for condition in document.must] == ["tenant", "doc"]
    assert replaced.key == PENDING_KEY and replaced.match.value.endswith(":0")
    assert client.delete.call_args.kwargs["wait"] is True
    await retriever.close()
    client.close.assert_awaited_once()
    assert retriever._embedding_client.is_closed


async def test_no_stale_delete_after_failed_embedding_or_upsert() -> None:
    retriever, client, _ = await store()
    client.upsert.side_effect = RuntimeError("upsert failed")
    with pytest.raises(RuntimeError):
        await retriever.upsert([chunk()])
    client.delete.assert_not_called()
    await retriever.close()


async def test_bounded_uploads_delete_stale_chunks_only_after_all_batches() -> None:
    retriever, client, _ = await store()
    retriever._settings.qdrant_upsert_batch_size = 1
    chunks = [chunk(), chunk("tenant/doc/1", ordinal=1)]
    await retriever.upsert(chunks)
    assert [len(call.kwargs["points"]) for call in client.upsert.await_args_list] == [1, 1]
    client.delete.assert_not_called()
    upsert, batches = client.upsert.side_effect, iter([True, False])

    async def second_batch_fails(*args: Any, **kwargs: Any) -> Any:
        if not next(batches):
            raise RuntimeError("second batch failed")
        return await upsert(*args, **kwargs)

    client.upsert.side_effect = second_batch_fails
    with pytest.raises(RuntimeError, match="second batch"):
        await retriever.upsert(chunks)
    client.delete.assert_not_called()
    client.delete_payload.reset_mock()
    client.upsert.side_effect = upsert
    await retriever.upsert(chunks)
    client.delete_payload.assert_awaited_once()
    await retriever.close()


async def test_new_collection_refuses_existing_destination_before_embedding() -> None:
    retriever, client, requests = await store()
    with pytest.raises(RetrievalError, match="already exists"):
        await retriever.create_empty_collection()
    client.create_collection.assert_not_called()
    assert not requests
    client.collection_exists.return_value = False
    client.create_collection.return_value = False
    with pytest.raises(RetrievalError, match="acknowledge"):
        await retriever.create_empty_collection()
    client.create_collection.return_value = True
    await retriever.create_empty_collection()
    indexes = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in client.create_payload_index.await_args_list
    }
    assert set(indexes) == {
        "tenant_id",
        "document_id",
        "allowed_groups",
        "published_day",
        "pending_write",
    }
    assert indexes["tenant_id"].is_tenant is True
    assert indexes["published_day"] == models.PayloadSchemaType.INTEGER
    assert all(call.kwargs["wait"] for call in client.create_payload_index.await_args_list)
    client.count.return_value = models.CountResult(count=0)
    assert await retriever.count() == 0
    assert client.count.call_args.kwargs["exact"] is True
    await retriever.close()


async def test_staging_upload_requires_new_collection_and_avoids_stale_deletes() -> None:
    retriever, client, requests = await store()
    with pytest.raises(RetrievalError, match="newly claimed"):
        await retriever.append_staging([chunk()])
    assert not requests
    client.collection_exists.return_value = False
    await retriever.create_empty_collection()
    client.collection_exists.return_value = True
    await retriever.append_staging([chunk()])
    client.upsert.assert_awaited_once()
    client.delete.assert_not_called()
    await retriever.close()


async def test_explicit_embedding_space_is_transport_independent_and_opt_in() -> None:
    base = Settings(
        demo_token=SecretStr("testing-only"),
        embedding_space_id="tei-1.8-float16:model@revision",
    )
    first = QdrantRetriever(base)
    second = QdrantRetriever(
        base.model_copy(update={"embedding_base_url": "http://127.0.0.1:8000/v1"})
    )
    different = QdrantRetriever(base.model_copy(update={"embedding_space_id": "other-space"}))
    legacy = QdrantRetriever(base.model_copy(update={"embedding_space_id": ""}))
    try:
        assert first._identity == second._identity
        assert first._identity["ledger_schema"] == 3
        assert "embedding_endpoint" not in first._identity
        assert different._identity != first._identity
        assert legacy._identity["ledger_schema"] == 2
        assert "embedding_endpoint" not in legacy._identity
        assert legacy._identity != first._identity
    finally:
        for retriever in [first, second, different, legacy]:
            await retriever.close()


async def test_duplicate_and_cross_tenant_ids_rejected() -> None:
    retriever, client, requests = await store()
    with pytest.raises(RetrievalError, match="Duplicate"):
        await retriever.upsert([chunk(), chunk()])
    client.retrieve.return_value = [
        models.Record(
            id=str(uuid5(NAMESPACE_URL, chunk().id)),
            payload={"tenant_id": "other", "document_id": "doc"},
        )
    ]
    with pytest.raises(RetrievalError, match="different tenant"):
        await retriever.upsert([chunk()])
    assert not requests
    client.upsert.assert_not_called()
    await retriever.close()


async def test_readiness_is_read_only_and_bootstrap_provisions_explicitly() -> None:
    retriever, client, _ = await store()
    client.collection_exists.return_value = False
    client.get_collection.side_effect = RuntimeError("collection not found")
    assert not await retriever.ready()
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    client.update_collection.assert_not_called()
    client.get_collection.side_effect = None
    await retriever.bootstrap()
    kwargs = client.create_collection.call_args.kwargs
    assert kwargs["vectors_config"]["dense"].size == 32
    assert kwargs["sparse_vectors_config"]["sparse"].modifier == models.Modifier.IDF
    assert kwargs["metadata"]["embedding_model"] == "test-embedding"
    assert {call.kwargs["field_name"] for call in client.create_payload_index.await_args_list} == {
        "tenant_id",
        "document_id",
        "allowed_groups",
        "published_day",
        "pending_write",
    }
    assert await retriever.ready()
    client.create_collection.reset_mock()
    client.create_payload_index.reset_mock()
    client.collection_exists.return_value = True
    await retriever.bootstrap()
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    client.get_collection.side_effect = RuntimeError("unreachable")
    assert not await retriever.ready()
    client.update_collection.assert_not_called()
    await retriever.close()


async def test_bootstrap_tolerates_concurrent_provisioning() -> None:
    retriever, client, _ = await store()
    client.collection_exists.side_effect = [False, True]
    client.create_collection.side_effect = RuntimeError("already exists")
    await retriever.bootstrap()
    client.create_payload_index.assert_not_called()
    client.collection_exists.side_effect = [False, False]
    with pytest.raises(RuntimeError, match="already exists"):
        await retriever.bootstrap()
    await retriever.close()


async def test_readiness_does_not_wait_for_writers() -> None:
    retriever, client, _ = await store()
    entered, release = asyncio.Event(), asyncio.Event()
    upsert = client.upsert.side_effect

    async def blocked_upsert(*args: Any, **kwargs: Any) -> None:
        entered.set()
        await release.wait()
        await upsert(*args, **kwargs)

    client.upsert.side_effect = blocked_upsert
    writer = asyncio.create_task(retriever.upsert([chunk()]))
    await entered.wait()
    assert await asyncio.wait_for(retriever.ready(), timeout=1)
    release.set()
    await writer
    await retriever.close()


@pytest.mark.parametrize("mode", get_args(Quantization))
async def test_quantization_creation_and_dense_only_rescoring(mode: str) -> None:
    retriever, client, _ = await store()
    retriever._settings = retriever._settings.model_copy(
        update={"qdrant_quantization": mode, "qdrant_oversampling": 3.0}
    )
    client.collection_exists.return_value = False
    expected = retriever._quantization()
    client.get_collection.return_value.config.quantization_config = expected
    try:
        await retriever.bootstrap()
        assert await retriever.ready()
        kwargs = client.create_collection.call_args.kwargs
        assert kwargs["quantization_config"] == expected
        assert kwargs["vectors_config"]["dense"].on_disk == (True if mode != "none" else None)
        if mode == "scalar":
            assert isinstance(expected, models.ScalarQuantization)
            assert expected.scalar.type == models.ScalarType.INT8
            assert expected.scalar.quantile == 0.99
            assert expected.scalar.always_ram
        elif mode == "binary":
            assert isinstance(expected, models.BinaryQuantization)
            assert expected.binary.always_ram
        elif mode != "none":
            assert isinstance(expected, models.TurboQuantization)
            assert expected.turbo.bits == models.TurboQuantBitSize(mode.replace("turbo", "bits"))
            assert expected.turbo.always_ram
        else:
            assert expected is None
        await retriever.search(
            QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
        )
        dense, sparse = client.query_points.call_args.kwargs["prefetch"]
        assert dense.params.quantization.ignore == (mode == "none")
        assert dense.params.quantization.rescore is True
        assert dense.params.quantization.oversampling == 3.0
        assert sparse.params is None
        assert dense.filter == sparse.filter
        client.update_collection.assert_not_called()
    finally:
        await retriever.close()


@pytest.mark.parametrize("named_override", [None, models.Disabled.DISABLED])
async def test_quantization_mismatch_fails_without_mutating_collection(
    named_override: models.Disabled | None,
) -> None:
    retriever, client, requests = await store()
    retriever._settings = retriever._settings.model_copy(update={"qdrant_quantization": "scalar"})
    config = client.get_collection.return_value.config
    if named_override is not None:
        config.quantization_config = retriever._quantization()
        config.params.vectors["dense"].quantization_config = named_override
    try:
        with pytest.raises(RetrievalError, match="migrate the collection explicitly"):
            await retriever.search(
                QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
            )
        assert not await retriever.ready()
        assert not requests
        client.update_collection.assert_not_called()
        client.query_points.assert_not_called()
    finally:
        await retriever.close()


async def test_named_quantization_overrides_global_and_none_can_bypass_it() -> None:
    retriever, client, _ = await store()
    retriever._settings = retriever._settings.model_copy(update={"qdrant_quantization": "scalar"})
    config = client.get_collection.return_value.config
    config.params.vectors["dense"].quantization_config = retriever._quantization()
    config.quantization_config = models.BinaryQuantization(
        binary=models.BinaryQuantizationConfig(always_ram=True)
    )
    try:
        assert await retriever.ready()
        retriever._settings = retriever._settings.model_copy(update={"qdrant_quantization": "none"})
        assert await retriever.ready()
        await retriever.search(
            QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
        )
        dense = client.query_points.call_args.kwargs["prefetch"][0]
        assert dense.params.quantization.ignore is True
        client.update_collection.assert_not_called()
    finally:
        await retriever.close()


@pytest.mark.parametrize("oversampling", [0.5, 17.0, float("nan"), float("inf")])
def test_quantization_rejects_invalid_oversampling(oversampling: float) -> None:
    with pytest.raises(ValueError):
        Settings(demo_token=SecretStr("demo-test-token"), qdrant_oversampling=oversampling)


@pytest.mark.parametrize("mismatch", ["dimensions", "model", "identity", "sparse"])
async def test_incompatible_collection_is_rejected(mismatch: str) -> None:
    retriever, client, requests = await store()
    config = client.get_collection.return_value.config
    if mismatch == "dimensions":
        config.params.vectors["dense"].size = 64
    elif mismatch == "model":
        config.metadata["embedding_model"] = "other"
    elif mismatch == "identity":
        config.metadata = None
    else:
        config.params.sparse_vectors["sparse"].modifier = None
    with pytest.raises(RetrievalError, match="incompatible"):
        await retriever.search(
            QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
        )
    assert not requests
    assert not await retriever.ready()
    await retriever.close()


def paged(points: list[models.ScoredPoint]) -> Any:
    def query_points(*args: Any, **kwargs: Any) -> SimpleNamespace:
        offset = kwargs.get("offset") or 0
        return SimpleNamespace(points=points[offset : offset + kwargs["limit"]])

    return query_points


async def test_hybrid_filters_before_retrieval_and_defense_in_depth() -> None:
    retriever, client, _ = await store()
    rows = [
        chunk(),
        chunk("private", allowed_groups=["finance"]),
        chunk("wrong-tenant", tenant_id="other"),
        chunk("forbidden", allowed_groups=["admin"]),
        chunk("future", published_at=date(2025, 1, 1)),
    ]
    client.query_points.side_effect = paged(
        [
            models.ScoredPoint(id=i, version=1, score=1, payload=row.model_dump(mode="json"))
            for i, row in enumerate(rows)
        ]
    )
    query = QueryRequest(question="revenue", as_of=date(2024, 12, 31), top_k=5)
    principal = Principal(subject="user", tenant_id="tenant", groups=["finance"])
    hits = await retriever.search(query, principal)
    assert [hit.chunk.id for hit in hits] == ["tenant/doc/0", "private"]
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["query"] == models.RrfQuery(rrf=models.Rrf(k=2))
    query_filter = kwargs["query_filter"]
    assert query_filter.must[0].match.value == "tenant"
    assert query_filter.must[1].should[0].is_empty.key == "allowed_groups"
    assert query_filter.must[1].should[1].match.any == ["finance"]
    assert query.as_of is not None
    assert query_filter.must[2].range.lte == query.as_of.toordinal()
    assert all(prefetch.filter == query_filter for prefetch in kwargs["prefetch"])
    assert [prefetch.using for prefetch in kwargs["prefetch"]] == ["dense", "sparse"]
    await retriever.close()


def test_public_only_filter_and_deterministic_sparse() -> None:
    query_filter = QdrantRetriever._filter(
        QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
    )
    assert isinstance(query_filter.must, list)
    acl = query_filter.must[1]
    assert isinstance(acl, models.Filter)
    assert isinstance(acl.should, list)
    assert len(acl.should) == 1
    assert _sparse("Revenue debt revenue", document=True) == _sparse(
        "REVENUE debt revenue", document=True
    )
    vector = _sparse("revenue revenue", document=False)
    assert len(vector.indices) == 1 and vector.values == [1.0]
    assert _sparse("", document=False).indices == []


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"index": 0, "embedding": [1.0]}],
        [{"index": 1, "embedding": [1.0] * 32}],
        [{"index": 0, "embedding": [0.0] * 32}],
        [{"index": 0, "embedding": [True] * 32}],
        [{"index": 0, "embedding": ["1"] * 32}],
    ],
)
async def test_invalid_embeddings_do_not_write(rows: Any) -> None:
    retriever, client, _ = await store()
    await retriever._embedding_client.aclose()
    retriever._embedding_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": rows}))
    )
    with pytest.raises(RetrievalError, match="Invalid embedding"):
        await retriever.upsert([chunk()])
    client.upsert.assert_not_called()
    client.delete.assert_not_called()
    await retriever.close()


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (429, 3), (500, 3)])
async def test_embedding_http_errors_are_sanitized_and_only_transient_ones_retried(
    status: int, attempts: int
) -> None:
    retriever, client, _ = await store()
    await retriever._embedding_client.aclose()
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json={"error": "embedding-secret Revenue increased."})

    retriever._embedding_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    with pytest.raises(RetrievalError) as error:
        await retriever.upsert([chunk()])
    assert str(error.value) == f"Embedding endpoint returned HTTP {status}"
    assert len(requests) == attempts
    client.upsert.assert_not_called()
    client.delete.assert_not_called()
    await retriever.close()


async def embedding_server(
    respond: Callable[[dict[str, Any]], httpx.Response], **overrides: Any
) -> tuple[QdrantRetriever, list[dict[str, Any]]]:
    retriever, _, _ = await store(**overrides)
    await retriever._embedding_client.aclose()
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return respond(bodies[-1])

    retriever._embedding_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return retriever, bodies


def vectors(body: dict[str, Any], size: int, **extra: Any) -> httpx.Response:
    rows = [{"index": i, "embedding": [1.0] * size} for i in range(len(body["input"]))]
    return httpx.Response(200, json={"data": rows, **extra})


async def test_embedding_reorders_indices_and_rejects_model_mismatch() -> None:
    rows = [{"index": 1, "embedding": [2.0] * 32}, {"index": 0, "embedding": [1.0] * 32}]
    retriever, _ = await embedding_server(lambda _: httpx.Response(200, json={"data": rows}))
    assert await retriever._embed(["one", "two"]) == [[1.0] * 32, [2.0] * 32]
    await retriever.close()
    retriever, _ = await embedding_server(lambda body: vectors(body, 32, model="different"))
    with pytest.raises(RetrievalError, match="'different'.*'test-embedding'") as error:
        await retriever._embed(["one"])
    assert error.value.reason == "embedding_invalid"
    await retriever.close()


@pytest.mark.parametrize(
    "served", ["test-embedding", "org/test-embedding", "/models/Test-Embedding/", None]
)
async def test_other_spellings_of_the_served_model_are_accepted(served: str | None) -> None:
    retriever, _ = await embedding_server(lambda body: vectors(body, 32, model=served))
    assert await retriever._embed(["one"]) == [[1.0] * 32]
    await retriever.close()


async def test_declared_embedding_space_accepts_a_gateway_alias_with_one_warning() -> None:
    retriever, _ = await embedding_server(
        lambda body: vectors(body, 32, model="prod-embedder"), embedding_space_id="bge-m3@rev"
    )
    with capture_logs() as logs:
        await retriever._embed(["one"])
        await retriever._embed(["two"])
    assert [log["event"] for log in logs] == ["embedding_model_name_differs"]
    assert (logs[0]["configured"], logs[0]["served"]) == ("test-embedding", "prod-embedder")
    await retriever.close()


async def test_servers_that_refuse_dimensions_work_at_their_native_size() -> None:
    """vLLM rejects the field for every model that is not a Matryoshka model."""

    def vllm(body: dict[str, Any], native: int) -> httpx.Response:
        return httpx.Response(400) if "dimensions" in body else vectors(body, native)

    retriever, bodies = await embedding_server(lambda body: vllm(body, 32))
    assert await retriever._embed(["one"]) == [[1.0] * 32]
    assert bodies == [{"model": "test-embedding", "input": ["one"]}]
    await retriever.close()

    retriever, _ = await embedding_server(lambda body: vllm(body, 64))
    with pytest.raises(RetrievalError, match="LEDGER_EMBEDDING_DIMENSIONS=64") as error:
        await retriever._embed(["one"])
    assert error.value.reason == "embedding_rejected"
    await retriever.close()


async def test_matryoshka_vectors_are_shortened_by_the_server_on_request() -> None:
    retriever, bodies = await embedding_server(
        lambda body: vectors(body, body.get("dimensions", 64)), embedding_batch_size=1
    )
    assert await retriever._embed(["one", "two"]) == [[1.0] * 32] * 2
    assert [body.get("dimensions") for body in bodies] == [None, 32, 32], "learned once"
    await retriever.close()


@pytest.mark.parametrize("size", [16, 64])
async def test_vectors_of_the_wrong_size_are_never_accepted(size: int) -> None:
    retriever, _ = await embedding_server(lambda body: vectors(body, size))
    with pytest.raises(RetrievalError, match=f"expected 32 dimensions .* got {size}") as error:
        await retriever._embed(["one"])
    assert error.value.reason == "embedding_invalid"
    await retriever.close()


async def test_no_authorization_header_without_an_embedding_key() -> None:
    retriever, _, requests = await store()
    retriever._settings = retriever._settings.model_copy(update={"embedding_api_key": None})
    await retriever._embed(["one"])
    assert "authorization" not in requests[0].headers
    await retriever.close()


@pytest.mark.parametrize(
    ("fault", "reason", "text"),
    [
        (UnexpectedResponse(404, "", b"", httpx.Headers()), "index_missing", "does not exist"),
        (UnexpectedResponse(401, "", b"", httpx.Headers()), "index_rejected", "HTTP 401"),
        (UnexpectedResponse(503, "", b"", httpx.Headers()), "index_unavailable", "HTTP 503"),
        (
            ResponseHandlingException(httpx.ConnectError("secret-host")),
            "index_unavailable",
            "unreachable",
        ),
        ("model", "index_incompatible", "embedding_model is 'other' in the collection"),
        ("dimensions", "index_incompatible", "64 dimensions"),
    ],
)
async def test_unready_reason_is_logged_once_and_names_the_cause(
    fault: Exception | str, reason: str, text: str
) -> None:
    retriever, client, _ = await store()
    config = client.get_collection.return_value.config
    if isinstance(fault, Exception):
        client.get_collection.side_effect = fault
    elif fault == "model":
        config.metadata["embedding_model"] = "other"
    else:
        config.params.vectors["dense"].size = 64
    with capture_logs() as logs:
        assert not await retriever.ready()
        assert not await retriever.ready()
        with pytest.raises(RetrievalError) as error:
            await retriever.search(
                QueryRequest(question="revenue"), Principal(subject="u", tenant_id="tenant")
            )
    logs = [log for log in logs if log["event"] != "upstream_retry"]
    assert [(log["event"], log["reason"]) for log in logs] == [("retrieval_not_ready", reason)]
    assert text in logs[0]["detail"] and "secret-host" not in str(logs)
    assert error.value.reason == reason and str(error.value) == logs[0]["detail"]
    await retriever.close()


async def test_moving_the_embedding_server_keeps_the_index() -> None:
    retriever, client, _ = await store()
    client.get_collection.return_value.config.metadata["embedding_endpoint"] = (
        "http://localhost:8080/v1"  # stored by earlier builds
    )
    assert await retriever.ready()
    await retriever.close()


async def test_local_sdk_executes_real_sparse_dense_fusion() -> None:
    retriever, mock, _ = await store()
    await mock.close()
    retriever._client = AsyncQdrantClient(":memory:")
    assert not await retriever.ready()
    await retriever.bootstrap()
    assert await retriever.ready()
    await retriever.upsert(
        [
            chunk(),
            chunk("private", document_id="private", allowed_groups=["finance"]),
            chunk("foreign", document_id="foreign", tenant_id="foreign"),
        ]
    )
    hits = await retriever.search(
        QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
    )
    assert [hit.chunk.id for hit in hits] == ["tenant/doc/0"]
    await retriever.upsert([chunk("replacement")])
    hits = await retriever.search(
        QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
    )
    assert [hit.chunk.id for hit in hits] == ["replacement"]
    await retriever.close()


async def test_local_sdk_acl_asof_inclusive_and_tenant_scoped_replacement() -> None:
    retriever, mock, _ = await store()
    await mock.close()
    retriever._client = AsyncQdrantClient(":memory:")
    await retriever.upsert(
        [
            chunk(),
            chunk("finance", document_id="finance", allowed_groups=["finance", "audit"]),
            chunk("admin", document_id="admin", allowed_groups=["admin"]),
            chunk("future", document_id="future", published_at=date(2024, 1, 2)),
            chunk("foreign", tenant_id="foreign"),
        ]
    )
    query = QueryRequest(question="revenue", as_of=date(2024, 1, 1), top_k=10)
    public = Principal(subject="public", tenant_id="tenant")
    finance = Principal(subject="finance", tenant_id="tenant", groups=["finance"])
    foreign = Principal(subject="foreign", tenant_id="foreign")
    assert {hit.chunk.id for hit in await retriever.search(query, public)} == {"tenant/doc/0"}
    assert {hit.chunk.id for hit in await retriever.search(query, finance)} == {
        "tenant/doc/0",
        "finance",
    }
    assert {hit.chunk.id for hit in await retriever.search(query, foreign)} == {"foreign"}
    await retriever.upsert([chunk("replacement", allowed_groups=["admin"])])
    assert await retriever.search(query, public) == []
    assert {hit.chunk.id for hit in await retriever.search(query, finance)} == {"finance"}
    assert {hit.chunk.id for hit in await retriever.search(query, foreign)} == {"foreign"}
    admin = Principal(subject="admin", tenant_id="tenant", groups=["admin"])
    assert {hit.chunk.id for hit in await retriever.search(query, admin)} == {
        "replacement",
        "admin",
    }
    assert not await retriever.search(
        QueryRequest(question="revenue", as_of=date(2023, 12, 31)), finance
    )
    await retriever.close()


async def test_document_heads_leave_out_what_search_refuses() -> None:
    retriever, mock, _ = await store()
    await mock.close()
    retriever._client = AsyncQdrantClient(":memory:")
    await retriever.upsert(
        [
            chunk(),
            chunk("finance", document_id="finance", allowed_groups=["finance"]),
            chunk("broken", document_id="broken"),
        ]
    )
    # Written by something else: no ACL at all, which must not read as "public".
    await retriever._client.delete_payload(
        retriever._collection, keys=["allowed_groups"], points=[str(uuid5(NAMESPACE_URL, "broken"))]
    )
    seen = {head["document_id"] for head in await retriever.document_heads("tenant", [])}
    assert seen == {"doc"}
    everything = {head["document_id"] for head in await retriever.document_heads("tenant")}
    assert everything == {"doc", "finance"}
    await retriever.close()


async def test_concurrent_searches_run_in_parallel() -> None:
    retriever, client, _ = await store()
    started, release = 0, asyncio.Event()
    all_started = asyncio.Event()

    async def blocked_query(*args: Any, **kwargs: Any) -> SimpleNamespace:
        nonlocal started
        started += 1
        if started == 3:
            all_started.set()
        await release.wait()
        return SimpleNamespace(points=[])

    client.query_points.side_effect = blocked_query
    principal = Principal(subject="public", tenant_id="tenant")
    searches = [
        asyncio.create_task(retriever.search(QueryRequest(question="revenue"), principal))
        for _ in range(3)
    ]
    await asyncio.wait_for(all_started.wait(), timeout=2)
    # Neither side waits for the other: a write completes beside open searches.
    await asyncio.wait_for(retriever.upsert([chunk()]), timeout=2)
    client.upsert.assert_awaited_once()
    release.set()
    await asyncio.wait_for(asyncio.gather(*searches), timeout=2)
    await retriever.close()


async def test_writes_run_one_at_a_time_and_a_cancelled_waiter_writes_nothing() -> None:
    retriever, client, _ = await store()
    entered, release = asyncio.Event(), asyncio.Event()
    upsert = client.upsert.side_effect

    async def blocked_upsert(*args: Any, **kwargs: Any) -> None:
        entered.set()
        await release.wait()
        await upsert(*args, **kwargs)

    client.upsert.side_effect = blocked_upsert
    first = asyncio.create_task(retriever.upsert([chunk("first")]))
    await entered.wait()
    second = asyncio.create_task(retriever.upsert([chunk("second")]))
    cancelled = asyncio.create_task(retriever.delete_document("tenant", "doc"))
    await asyncio.sleep(0.05)
    assert client.upsert.await_count == 1
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    release.set()
    await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
    assert client.upsert.await_count == 2
    assert client.delete.await_count == 1, "the second upload's stale delete, none for the waiter"
    await retriever.close()


@pytest.mark.parametrize(
    "fusion,expected",
    [("hybrid", {"dense", "sparse"}), ("dense", {"dense"}), ("sparse", {"sparse"})],
)
async def test_fusion_modes_and_query_prefix(fusion: str, expected: set[str]) -> None:
    retriever, client, requests = await store()
    retriever._settings = retriever._settings.model_copy(
        update={"retrieval_fusion": fusion, "embedding_query_prefix": "query: "}
    )
    principal = Principal(subject="u", tenant_id="tenant")
    await retriever.search(QueryRequest(question="revenue growth"), principal)
    prefetch = client.query_points.call_args.kwargs["prefetch"]
    assert {item.using for item in prefetch} == expected
    if "dense" in expected:
        assert json.loads(requests[-1].content)["input"] == ["query: revenue growth"]
    else:
        assert requests == []


async def test_documents_are_embedded_with_contextual_title_header() -> None:
    retriever, client, requests = await store()
    await retriever.upsert([chunk()])
    assert json.loads(requests[-1].content)["input"] == ["Results\nRevenue increased."]
    assert retriever._identity["chunk_text"] == "title-header-v1"


async def test_embedding_requests_are_sub_batched_in_order() -> None:
    retriever, _, requests = await store()
    retriever._settings = retriever._settings.model_copy(update={"embedding_batch_size": 2})
    chunks = [chunk(f"tenant/doc/{i}", ordinal=i, text=f"text {i}") for i in range(5)]
    await retriever.upsert(chunks)
    assert [len(json.loads(r.content)["input"]) for r in requests] == [2, 2, 1]
    assert json.loads(requests[2].content)["input"] == ["Results\ntext 4"]


async def profiled_store(
    profile: str, summary_version: str = "", *, collection_metadata: dict[str, Any]
) -> QdrantRetriever:
    retriever, client, _ = await store(chunk_profile=profile, chunk_summary_version=summary_version)
    client.get_collection.return_value.config.metadata = collection_metadata
    return retriever


async def test_v1_identity_stays_compatible_with_legacy_collections() -> None:
    retriever, _, _ = await store()
    assert "chunk_profile" not in retriever._identity
    assert "chunk_summary_version" not in retriever._identity
    await retriever._ensure_collection(create=False)
    await retriever.close()


def test_contextual_profiles_extend_the_collection_identity() -> None:
    base = {
        "demo_token": SecretStr("demo-test-token"),
        "retrieval_backend": "qdrant",
        "embedding_base_url": "https://embedding.test/v1",
        "embedding_api_key": SecretStr("embedding-secret"),
    }
    v2 = QdrantRetriever(Settings(**base, chunk_profile="v2"))
    assert v2._identity["chunk_text"] == "contextual-v2"
    assert v2._identity["chunk_profile"] == "v2"
    assert "chunk_summary_version" not in v2._identity
    v3 = QdrantRetriever(
        Settings(**base, chunk_profile="v3", chunk_summary_version="s1/gemini-3.5-flash-lite")
    )
    assert v3._identity["chunk_text"] == "contextual-v3"
    assert v3._identity["chunk_summary_version"] == "s1/gemini-3.5-flash-lite"


async def test_profile_mismatch_fails_closed_with_actionable_error() -> None:
    legacy, _, _ = await store()
    retriever = await profiled_store("v2", collection_metadata=dict(legacy._identity))
    with pytest.raises(RetrievalError, match=r"chunk profile v1 .* configured for v2"):
        await retriever._ensure_collection(create=False)
    await retriever.close()
    await legacy.close()


async def test_summary_version_mismatch_fails_closed() -> None:
    built = await profiled_store("v3", "s1/model-a", collection_metadata={})
    stale = dict(built._identity, chunk_profile="v3", chunk_summary_version="s0/model-a")
    retriever = await profiled_store("v3", "s1/model-a", collection_metadata=stale)
    with pytest.raises(RetrievalError, match=r"summaries s0/model-a"):
        await retriever._ensure_collection(create=False)
    await retriever.close()
    await built.close()


@pytest.mark.parametrize(
    ("profile", "summary_version"),
    [("v1", ""), ("v2", ""), ("v3", "s1/model-a")],
)
async def test_matching_profile_readiness_is_read_only(profile: str, summary_version: str) -> None:
    retriever, client, _ = await store(chunk_profile=profile, chunk_summary_version=summary_version)
    assert await retriever.ready()
    client.collection_exists.assert_not_called()
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    client.update_collection.assert_not_called()
    await retriever.close()


@pytest.mark.parametrize(
    ("configured", "stored"),
    [("v1", "v2"), ("v1", "v3"), ("v2", "v1"), ("v2", "v3"), ("v3", "v1"), ("v3", "v2")],
)
async def test_profile_mismatch_blocks_reads_and_writes_without_side_effects(
    configured: str, stored: str
) -> None:
    retriever, client, requests = await store(
        chunk_profile=configured,
        chunk_summary_version="s1/model-a" if configured == "v3" else "",
    )
    client.get_collection.return_value.config.metadata["chunk_profile"] = stored
    assert not await retriever.ready()
    with pytest.raises(RetrievalError, match="chunk profile"):
        await retriever.search(
            QueryRequest(question="revenue"), Principal(subject="user", tenant_id="tenant")
        )
    with pytest.raises(RetrievalError, match="chunk profile"):
        await retriever.upsert([chunk()])
    assert not requests
    client.query_points.assert_not_called()
    client.upsert.assert_not_called()
    client.delete.assert_not_called()
    client.update_collection.assert_not_called()
    await retriever.close()


async def test_profile_label_alone_cannot_relabel_legacy_index_text() -> None:
    retriever, client, _ = await store(chunk_profile="v2")
    client.get_collection.return_value.config.metadata["chunk_text"] = "title-header-v1"
    with pytest.raises(RetrievalError, match="embedding/schema identity is incompatible"):
        await retriever._ensure_collection(create=False)
    client.update_collection.assert_not_called()
    await retriever.close()


def test_summary_version_is_required_exactly_for_v3() -> None:
    base = {"demo_token": SecretStr("demo-test-token")}
    with pytest.raises(ValueError, match="requires LEDGER_CHUNK_SUMMARY_VERSION"):
        Settings(**base, chunk_profile="v3")
    with pytest.raises(ValueError, match="applies only to chunk profile v3"):
        Settings(**base, chunk_profile="v2", chunk_summary_version="s1/model")


async def test_replacement_order_hides_confirms_publishes_counts_then_deletes() -> None:
    retriever, client, _ = await store()
    shared = str(uuid5(NAMESPACE_URL, "shared"))
    await retriever.upsert([chunk("shared"), chunk("old", ordinal=1)])
    client.reset_mock()
    await retriever.upsert([chunk("fresh"), chunk("shared", ordinal=1)])
    writes = ["upsert", "set_payload", "count", "delete_payload", "delete"]
    calls = [call for call in client.mock_calls if call[0] in [*writes, "scroll"]]
    assert [call[0] for call in calls] == [
        "scroll",  # what the upload is going to replace
        "scroll",  # unchanged since then
        "upsert",
        "scroll",  # still unchanged beside the new chunks
        "set_payload",
        "upsert",
        "scroll",  # every chunk in place
        "delete_payload",
        "count",
        "delete",
    ]
    fresh, hide, rewrite, publish, _, delete = [
        call.kwargs for call in calls if call[0] != "scroll"
    ]
    marker = fresh["points"][0].payload["pending_write"]
    write_id, _, size = marker.partition(":")
    assert size == "2"
    assert [point.id for point in rewrite["points"]] == [shared]
    assert rewrite["points"][0].payload["pending_write"] == marker
    assert hide["payload"] == {"pending_write": f"{write_id}:0"}
    assert hide["points"].must_not[0].match.value == marker
    assert publish["points"].must[1].match.value == marker
    leftovers = delete["points_selector"].filter
    assert leftovers.must[1].match.value == f"{write_id}:0"
    for selector in (hide["points"], publish["points"], leftovers):
        assert [c.match.value for c in selector.must[0].must] == ["tenant", "doc"]
    client.update_collection.assert_not_called()
    await retriever.close()


async def test_corrupt_points_are_counted_logged_without_content_and_refilled() -> None:
    retriever, client, _ = await store()
    secret = "Confidential merger terms"
    valid = [chunk(f"valid-{i}", text=secret) for i in range(4)]
    points = [
        models.ScoredPoint(id=0, version=1, score=1, payload={"text": secret}),
        models.ScoredPoint(id=1, version=1, score=1, payload=None),
        models.ScoredPoint(
            id=2,
            version=1,
            score=1,
            payload=chunk("leak", tenant_id="other", text=secret).model_dump(mode="json"),
        ),
        *[
            models.ScoredPoint(id=3 + i, version=1, score=1, payload=c.model_dump(mode="json"))
            for i, c in enumerate(valid)
        ],
    ]
    client.query_points.side_effect = paged(points)
    with capture_logs() as logs:
        hits = await retriever.search(
            QueryRequest(question="revenue", top_k=3), Principal(subject="u", tenant_id="tenant")
        )
    assert [hit.chunk.id for hit in hits] == ["valid-0", "valid-1", "valid-2"]
    pages = [(c.kwargs["offset"], c.kwargs["limit"]) for c in client.query_points.call_args_list]
    assert pages == [(0, 3), (3, 3)]
    counter = retriever.collectors()[0]
    assert counter.labels("invalid_payload")._value.get() == 2
    assert counter.labels("filter_violation")._value.get() == 1
    assert [log["event"] for log in logs] == ["qdrant_points_rejected"]
    assert logs[0]["reasons"] == {"invalid_payload": 2, "filter_violation": 1}
    assert secret not in str(logs) and "leak" not in str(logs)

    client.query_points.side_effect = paged(points[:3])
    assert (
        await retriever.search(
            QueryRequest(question="revenue", top_k=3), Principal(subject="u", tenant_id="tenant")
        )
        == []
    )
    assert client.query_points.call_count == 4, "an exhausted candidate pool stops refilling"
    await retriever.close()


async def test_legacy_mode_refuses_an_ann_provisioned_collection() -> None:
    from ledger_rag.retrieval.ann import PROFILES, ann_identity

    retriever, client, _ = await store()
    metadata = dict(retriever._identity)
    metadata.update(ann_identity(PROFILES["scalar_int8_oversample"], 32))
    client.get_collection.return_value.config.metadata = metadata
    assert not await retriever.ready()
    await retriever._embedding_client.aclose()


async def test_ann_readiness_rejects_partitioning_drift_in_both_directions() -> None:
    from ledger_rag.retrieval.ann import PROFILES, vector_params

    profile = PROFILES["hnsw_balanced"]
    for configured, provisioned in ((False, True), (True, False)):
        retriever, client, _ = await store(
            qdrant_ann_strategy="hnsw_balanced", qdrant_tenant_partitioned=configured
        )
        other, other_client, _ = await store(
            qdrant_ann_strategy="hnsw_balanced", qdrant_tenant_partitioned=provisioned
        )
        params = client.get_collection.return_value.config.params
        params.vectors = {"dense": vector_params(profile, 32, tenant_partitioned=provisioned)}
        client.get_collection.return_value.config.metadata = dict(other._identity)
        assert not await retriever.ready()
        await retriever._embedding_client.aclose()
        await other._embedding_client.aclose()


@pytest.mark.parametrize(
    ("url", "reused"),
    [("http://qdrant:6333", 0), ("http://10.0.0.5:6333", 0), ("https://x.cloud.test:6333", 20)],
)
async def test_only_tls_connections_to_qdrant_are_reused(url: str, reused: int) -> None:
    retriever = QdrantRetriever(
        Settings(
            demo_token=SecretStr("demo-test-token"),
            qdrant_url=url,
            retrieval_backend="qdrant",
            embedding_base_url="http://embedding.test/v1",
        )
    )
    try:
        limits = retriever._client._client._rest_args["limits"]
        assert limits.max_keepalive_connections == reused
    finally:
        await retriever.close()


LOST = ResponseHandlingException(httpx.RemoteProtocolError("server disconnected"))


@pytest.mark.parametrize("step", ["get_collection", "query_points"])
async def test_a_search_survives_a_dropped_connection(
    step: str, no_retry_sleep: list[float]
) -> None:
    retriever, client, requests = await store()
    reply = {
        "get_collection": client.get_collection.return_value,
        "query_points": SimpleNamespace(points=[]),
    }[step]
    client.query_points.return_value = SimpleNamespace(points=[])
    getattr(client, step).side_effect = [LOST, reply]
    who = Principal(subject="u", tenant_id="tenant")
    assert await retriever.search(QueryRequest(question="revenue"), who) == []
    assert getattr(client, step).await_count == 2
    assert len(requests) == 1, "the question is embedded once"
    await retriever.close()


async def test_a_search_gives_up_when_the_server_stays_away_or_refuses(
    no_retry_sleep: list[float],
) -> None:
    retriever, client, _ = await store()
    who = Principal(subject="u", tenant_id="tenant")
    client.query_points.side_effect = LOST
    with pytest.raises(RetrievalError, match="unreachable"):
        await retriever.search(QueryRequest(question="revenue"), who)
    assert client.query_points.await_count == 1 + retriever._retry.max_retries
    client.query_points.reset_mock()
    client.query_points.side_effect = UnexpectedResponse(400, "", b"", httpx.Headers())
    with pytest.raises(RetrievalError, match="HTTP 400"):
        await retriever.search(QueryRequest(question="revenue"), who)
    assert client.query_points.await_count == 1
    await retriever.close()
