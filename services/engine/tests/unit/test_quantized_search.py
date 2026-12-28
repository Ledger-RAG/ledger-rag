"""Every vector compression mode against a real Qdrant server (``LEDGER_TEST_QDRANT_URL``).

The in-memory client ignores quantization, so only a server shows that a mode is accepted,
reads back as configured and still finds the right chunks.
"""

import json
import math
import os
import random
import re
from collections.abc import AsyncIterator
from datetime import date
from typing import get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient

from ledger_rag.core.config import Quantization, Settings
from ledger_rag.core.models import Chunk, Principal, QueryRequest
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError

URL = os.environ.get("LEDGER_TEST_QDRANT_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="LEDGER_TEST_QDRANT_URL is not set")
DIMENSIONS = 128
READER = Principal(subject="reader", tenant_id="acme")


def _vector(text: str) -> list[float]:
    """One random direction per item, shared by its chunk and the question for it."""
    item = re.search(r"item \d+", text)
    source = random.Random(item[0] if item else text)
    raw = [source.gauss(0, 1) for _ in range(DIMENSIONS)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _embed(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    rows = [{"index": i, "embedding": _vector(text)} for i, text in enumerate(body["input"])]
    return httpx.Response(200, json={"model": body["model"], "data": rows})


@pytest.fixture
async def collection() -> AsyncIterator[str]:
    name = f"ledger-test-{uuid4().hex[:12]}"
    yield name
    client = AsyncQdrantClient(url=URL)
    await client.delete_collection(name)
    await client.close()


async def _store(collection: str, mode: Quantization, strategy: str = "legacy") -> QdrantRetriever:
    settings = Settings(
        demo_token=SecretStr("demo-test-token"),
        retrieval_backend="qdrant",
        retrieval_fusion="dense",
        qdrant_url=URL,
        qdrant_collection=collection,
        qdrant_quantization=mode,
        qdrant_ann_strategy=strategy,  # type: ignore[arg-type]
        embedding_base_url="http://embeddings.test/v1",
        embedding_dimensions=DIMENSIONS,
    )
    store = QdrantRetriever(settings)
    await store._embedding_client.aclose()
    store._embedding_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_embed), base_url="http://embeddings.test/v1/"
    )
    return store


def _chunks(count: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{i}",
            document_id=f"d{i}",
            tenant_id="acme",
            title="",
            text=f"item {i}",
            parent_text="",
            source="https://example.test",
            published_at=date(2024, 1, 1),
            ordinal=0,
            content_hash=str(i),
        )
        for i in range(count)
    ]


@pytest.mark.parametrize(
    ("mode", "strategy"),
    [
        *((mode, "legacy") for mode in get_args(Quantization)),
        ("none", "scalar_int8_oversample"),
        ("none", "turbo4_oversample"),
    ],
)
async def test_a_compressed_index_is_ready_and_finds_the_right_chunk(
    collection: str, mode: Quantization, strategy: str
) -> None:
    store = await _store(collection, mode, strategy)
    try:
        await store.bootstrap()
        await store.upsert(_chunks(60))
        assert await store.ready()
        for wanted in (0, 17, 59):
            query = QueryRequest(question=f"find item {wanted}", top_k=3)
            hits = await store.search(query, READER)
            assert hits[0].chunk.id == f"c{wanted}"
    finally:
        await store.close()


async def test_another_compression_mode_is_refused_until_migrated(collection: str) -> None:
    built = await _store(collection, "turbo4")
    other = await _store(collection, "turbo8")
    try:
        await built.bootstrap()
        assert not await other.ready()
        with pytest.raises(RetrievalError, match="migrate the collection explicitly"):
            await other.search(QueryRequest(question="find item 1"), READER)
        assert await built.ready()
    finally:
        await built.close()
        await other.close()


@pytest.mark.parametrize("strategy", ["legacy", "turbo4_oversample"])
async def test_a_search_returns_only_what_the_reader_may_see(
    collection: str, strategy: str
) -> None:
    public, finance, legal, foreign, later = _chunks(5)
    chunks = [
        public,
        finance.model_copy(update={"allowed_groups": ["finance", "board"]}),
        legal.model_copy(update={"allowed_groups": ["legal"]}),
        foreign.model_copy(update={"tenant_id": "other"}),
        later.model_copy(update={"published_at": date(2025, 1, 1)}),
    ]
    store = await _store(collection, "none", strategy)
    query = QueryRequest(question="find item 0", top_k=10, as_of=date(2024, 12, 31))

    async def seen(tenant: str, *groups: str) -> set[str]:
        reader = Principal(subject="reader", tenant_id=tenant, groups=list(groups))
        return {hit.chunk.id for hit in await store.search(query, reader)}

    try:
        await store.bootstrap()
        await store.upsert(chunks)
        assert await seen("acme") == {"c0"}
        assert await seen("acme", "finance") == {"c0", "c1"}
        assert await seen("acme", "board", "legal") == {"c0", "c1", "c2"}
        assert await seen("other", "finance") == {"c3"}
        assert await store.update_document_acl("acme", "d0", ["legal"]) == 1
        assert await seen("acme") == set()
        assert await store.update_document_acl("acme", "d1", []) == 1
        assert await seen("acme") == {"c1"}
        # Nothing had to be dropped after the search: the filter itself is right.
        assert not store._rejected_points.collect()[0].samples
    finally:
        await store.close()
