"""CRAG over the real RagService retrieval path with hierarchical child indexing."""

from datetime import date

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document, Hit, Principal, QueryRequest
from ledger_rag.ingestion.hierarchical import (
    InMemoryParentStore,
    ParentChildExpander,
    chunk_hierarchical,
)
from ledger_rag.orchestration.crag import CragContext, initial_state, run_crag
from ledger_rag.orchestration.service import RagService
from ledger_rag.retrieval.memory import MemoryRetriever
from tests.unit.test_core import FakeProvider

FILING = """Item 7. Management's Discussion and Analysis

RESULTS OF OPERATIONS

ACME revenue results in 2024 are shown in the following table (in millions):

| Segment | 2024 | 2023 |
|---|---|---|
| Cloud | 100 | 90 |
| Retail | 50 | 55 |
"""


def acme(doc_id: str, text: str, tenant: str = "demo", groups: list[str] | None = None) -> Document:
    return Document(
        id=doc_id,
        tenant_id=tenant,
        title="ACME annual report 2024",
        text=text,
        source=f"urn:{doc_id}",
        published_at=date(2025, 2, 1),
        allowed_groups=groups or [],
    )


async def test_refinement_and_parent_expansion_never_cross_acl_or_tenant(
    settings: Settings, principal: Principal
) -> None:
    store = MemoryRetriever()
    built = chunk_hierarchical(acme("ACME/2024/page_5.pdf", FILING))
    restricted = chunk_hierarchical(
        acme("ACME/2024/page_6.pdf", FILING.replace("100", "777"), groups=["finance"])
    )
    foreign = chunk_hierarchical(acme("ACME/2024/page_7.pdf", FILING, tenant="rival"))
    await store.upsert([*built.children, *restricted.children, *foreign.children])
    parents = InMemoryParentStore([*built.parents, *restricted.parents, *foreign.parents])
    provider = FakeProvider([{"content": "Cloud revenue was 100 in 2024 [C1]."}])
    service = RagService(settings, store, provider)
    query = QueryRequest(question="ACME revenue 2024", as_of=date(2025, 12, 31), top_k=3)
    expander = ParentChildExpander(parents)

    async def retrieve(q: QueryRequest, who: Principal) -> tuple[list[Hit], float]:
        hits, ms = await service.retrieve(q, who)
        return (await expander.expand(hits, q, who)).hits, ms

    seed = QueryRequest(question="ACME overview", top_k=3, as_of=query.as_of)
    seed_hits, _ = await retrieve(seed, principal)
    state = await run_crag(
        initial_state(query, seed_hits),
        CragContext(
            query=query,
            principal=principal,
            provider=provider,
            retrieve=retrieve,
            max_tool_rounds=2,
            on_activity=None,
        ),
    )
    texts = " ".join(c.quote for c in state["citations"])
    assert "777" not in texts and "rival" not in texts
    assert {c.document_id for c in state["citations"]} <= {"ACME/2024/page_5.pdf"}
    assert state["content"] == "Cloud revenue was 100 in 2024 [C1]."
