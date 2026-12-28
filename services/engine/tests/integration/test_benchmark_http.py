"""The HTTP load benchmark against the real application, in process."""

import httpx
import pytest

from ledger_rag.api.app import create_app
from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.retrieval.memory import MemoryRetriever
from scripts.benchmark_http import LoadConfig, benchmark
from tests.unit.test_core import FakeProvider


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("question", "abstains"), [("Revenue?", False), ("Zebras?", True)])
async def test_benchmark_reads_the_real_contract(
    settings: Settings,
    document: Document,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    question: str,
    abstains: bool,
) -> None:
    monkeypatch.setenv("LEDGER_BENCHMARK_TOKEN", "test-only-token")
    store = MemoryRetriever()
    store.chunks = {chunk.id: chunk for chunk in chunk_document(document)}
    provider = FakeProvider([{"content": "Revenue was USD 120 million in 2024 [C1]."}] * 3)
    app = create_app(settings, store, provider)
    async with app.router.lifespan_context(app):
        result = await benchmark(
            LoadConfig(question=question, requests=3, warmup=0, concurrency=1, stream=stream),
            transport=httpx.ASGITransport(app=app),
        )
    assert result["errors"] == {} and result["succeeded"] == 3
    assert result["abstained_successes"] == (3 if abstains else 0)
    measured = 3 if stream else 0
    for stage in ("first_event_successful_sse", "ttfe_successful_sse"):
        assert result["latency_sample_counts"][stage] == measured
    assert result["latency_sample_counts"]["validated_answer_successful"] == 3


async def test_benchmark_reports_the_stream_error_code(
    settings: Settings, document: Document, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(MemoryRetriever):
        async def search(self, *args: object) -> list[object]:  # type: ignore[override]
            raise TimeoutError

    monkeypatch.setenv("LEDGER_BENCHMARK_TOKEN", "test-only-token")
    app = create_app(settings, Broken(), FakeProvider([]))
    async with app.router.lifespan_context(app):
        result = await benchmark(
            LoadConfig(requests=2, warmup=0, stream=True),
            transport=httpx.ASGITransport(app=app),
        )
    assert result["succeeded"] == 0 and result["errors"] == {"sse_deadline": 2}
