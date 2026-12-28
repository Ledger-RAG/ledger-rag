"""Company names from the index: recognition, caching and refresh."""

import asyncio
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from ledger_rag.core.models import Principal
from ledger_rag.planning import catalog
from ledger_rag.planning.analysis import Gazetteer
from ledger_rag.planning.catalog import CorpusCompanies
from ledger_rag.retrieval.memory import MemoryRetriever


def head(company: str, document_id: str = "report.md") -> dict[str, Any]:
    return {"document_id": document_id, "title": "Report", "metadata": {"company": company}}


@pytest.mark.parametrize(
    "company,question",
    [
        ("Acme Holdings, Inc.", "What did Acme Holdings, Inc. earn?"),
        ("Northwind Robotics", "And Northwind Robotics."),
        ("ZQX", "ZQX revenue?"),
    ],
)
def test_declared_company_names_are_recognized(company: str, question: str) -> None:
    assert Gazetteer.from_index([head(company)]).companies(question) == [company]


def test_ticker_style_document_ids_need_no_metadata() -> None:
    gazetteer = Gazetteer.from_index([{"document_id": "ADI/2009/page_1.pdf", "title": "x"}])
    assert gazetteer.companies("ADI revenue in 2009") == ["ADI"]


class Index:
    def __init__(self) -> None:
        self.company = "Northwind Robotics"
        self.calls: list[tuple[str, list[str]]] = []
        self.error: Exception | None = None

    async def heads(self, tenant_id: str, groups: Sequence[str]) -> list[dict[str, Any]]:
        self.calls.append((tenant_id, list(groups)))
        await asyncio.sleep(0)
        if self.error:
            raise self.error
        return [head(self.company)]


PRINCIPAL = Principal(subject="s", tenant_id="t", groups=["b", "a"])


async def test_concurrent_questions_share_one_read_and_stale_names_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr(catalog, "time", SimpleNamespace(monotonic=lambda: now[0]))
    index = Index()
    companies = CorpusCompanies(index.heads, ttl_seconds=60)

    first, second = await asyncio.gather(
        companies.gazetteer(PRINCIPAL), companies.gazetteer(PRINCIPAL)
    )
    assert first is second and index.calls == [("t", ["a", "b"])]

    index.company, now[0] = "Harbor Foods", 61.0
    assert await companies.gazetteer(PRINCIPAL) is first  # no question waits for a refresh
    await asyncio.sleep(0.05)
    assert (await companies.gazetteer(PRINCIPAL)).companies("Harbor Foods") == ["Harbor Foods"]
    await companies.close()


async def test_a_failed_read_is_raised_and_old_names_are_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr(catalog, "time", SimpleNamespace(monotonic=lambda: now[0]))
    index = Index()
    companies = CorpusCompanies(index.heads, ttl_seconds=60)
    await companies.gazetteer(PRINCIPAL)

    index.error, now[0] = RuntimeError("index down"), 61.0
    await companies.gazetteer(PRINCIPAL)
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError, match="index down"):
        await companies.gazetteer(PRINCIPAL)


async def test_the_index_is_found_behind_retriever_decorators() -> None:
    class Decorator:
        def __init__(self, inner: object) -> None:
            self.inner = inner

    assert CorpusCompanies.from_retriever(Decorator(Decorator(MemoryRetriever()))) is not None
    assert CorpusCompanies.from_retriever(Decorator(object())) is None


async def test_a_large_index_never_holds_up_a_question(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(catalog, "time", SimpleNamespace(monotonic=lambda: now[0]))
    release = asyncio.Event()
    index = Index()

    async def slow(tenant_id: str, groups: Sequence[str]) -> list[dict[str, Any]]:
        heads = await index.heads(tenant_id, groups)
        await release.wait()
        now[0] += 5  # what reading this index costs
        return heads

    companies = CorpusCompanies(slow, ttl_seconds=60)
    question = "Northwind Robotics revenue?"
    assert (await companies.gazetteer(PRINCIPAL, wait_seconds=0.01)).companies(question) == []
    release.set()
    known = await companies.gazetteer(PRINCIPAL)
    assert known.companies(question) == ["Northwind Robotics"] and len(index.calls) == 1

    now[0] = 400.0  # past the minimum age, but reading it again already would cost too much
    assert await companies.gazetteer(PRINCIPAL) is known and not companies._loading
    now[0] = 506.0
    assert await companies.gazetteer(PRINCIPAL) is known and companies._loading
    await companies.close()
