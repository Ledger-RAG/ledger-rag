from datetime import date

import pytest

from ledger_rag.core.models import Chunk, Document, Hit, Principal, Profile, QueryRequest
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.table_boost import (
    BoostConfig,
    TableBoost,
    TableBoostRetriever,
    parse_question,
    profile_chunk,
    score_chunk,
)


def make_chunk(
    text: str,
    *,
    cid: str = "c",
    title: str = "Filing",
    metadata: dict[str, str] | None = None,
    index_text: str | None = None,
    tenant: str = "demo",
    groups: list[str] | None = None,
    published: date = date(2024, 2, 1),
) -> Chunk:
    return Chunk(
        id=cid,
        document_id=cid,
        tenant_id=tenant,
        title=title,
        text=text,
        parent_text=text,
        source="urn:test",
        published_at=published,
        allowed_groups=groups or [],
        ordinal=0,
        content_hash=cid,
        index_text=index_text,
        metadata=metadata or {},
    )


def table(head: str, *rows: str) -> str:
    return "\n".join([head, "|---|---|---|", *rows])


T2023 = table(
    "| ($ in millions) | 2023 | 2022 |",
    "| Net sales | 4,820 | 4,310 |",
    "| Net income | 498 | 405 |",
)
T2021 = table(
    "| ($ in millions) | 2021 | 2020 |",
    "| Net sales | 3,975 | 3,600 |",
    "| Net income | 367 | 300 |",
)
TTHOUSANDS = table("| ($ in thousands) | 2023 | 2022 |", "| Net sales | 4,820,000 | 4,310,000 |")


def test_question_anchors() -> None:
    anchors = parse_question(
        "What was Apple's net sales in Q3 FY2023, in millions, versus FY22 (AAPL)?"
    )
    assert anchors.years == {2023, 2022}
    assert anchors.quarters == {3} and anchors.quarterly
    assert anchors.scales == {"million"}
    assert {"apple", "aapl"} <= anchors.entities
    assert "net" in anchors.terms and "sale" in anchors.terms and "2023" not in anchors.terms
    assert parse_question("what was the third quarter revenue").quarters == {3}
    assert parse_question("Margin fell 25 bps").scales == {"bps"}
    # Amounts such as $2,023 or 2023.5 are not years.
    assert parse_question("revenue of $2,023 or 2023.5").years == frozenset()


def test_two_digit_fiscal_years_pivot_like_four_digit_years() -> None:
    assert parse_question("net sales FY99 versus FY'05").years == {1999, 2005}
    assert parse_question("revenue in FY50 and FY49").years == {1950, 2049}
    assert parse_question("revenue FY2023").years == {2023}
    profile = profile_chunk(
        make_chunk(table("| ($ in millions) | FY98 | FY97 |", "| Sales | 5 | 4 |"))
    )
    assert profile.header_years == {1998, 1997}


def test_chunk_profile_reads_markdown_and_v2_index_text() -> None:
    profile = profile_chunk(make_chunk(T2023))
    assert profile.is_table and profile.scales == {"million"}
    assert profile.header_years == {2023, 2022}
    assert profile.row_labels == ("Net sales", "Net income")
    indexed = make_chunk(
        "prose only",
        index_text="Units: ($ in millions)\nColumn: FY2021\nNet sales | 2021: 3,975",
    )
    profile = profile_chunk(indexed)
    assert profile.is_table and "Net sales" in profile.row_labels
    assert profile.scales == {"million"} and 2021 in profile.years
    assert not profile_chunk(make_chunk("Plain prose about revenue.")).is_table


def test_period_scale_and_row_signals_order_candidates() -> None:
    boost = TableBoost()
    question = "What were net sales in 2023 in millions?"
    hits = [
        Hit(chunk=make_chunk(T2021, cid="old"), score=1.0),
        Hit(chunk=make_chunk(TTHOUSANDS, cid="thousands"), score=0.99),
        Hit(chunk=make_chunk(T2023, cid="right"), score=0.95),
    ]
    ranked = boost.rerank(question, hits)
    assert [hit.chunk.id for hit in ranked][0] == "right"
    assert [hit.score for hit in ranked if hit.chunk.id == "right"] == [0.95]  # untouched
    detail = {item.hit.chunk.id: item.boost.components for item in boost.rank(question, hits)}
    assert detail["old"]["period"] < 0 < detail["right"]["period"]
    assert detail["thousands"]["scale"] < 0 < detail["right"]["scale"]


def test_fiscal_shorthand_and_quarters() -> None:
    boost = TableBoost()
    quarterly = make_chunk(
        table("| ($ in millions) | Q3 2023 | Q3 2022 |", "| Net sales | 1,200 | 1,100 |"), cid="q"
    )
    annual = make_chunk(T2023, cid="a")
    assert (
        boost.rerank(
            "net sales FY23", [Hit(chunk=quarterly, score=1.0), Hit(chunk=annual, score=0.98)]
        )[0].chunk.id
        == "a"
    )
    asked = boost.rerank(
        "net sales in the third quarter of 2023",
        [Hit(chunk=annual, score=1.0), Hit(chunk=quarterly, score=0.98)],
    )
    assert asked[0].chunk.id == "q"


def test_entity_anchor_uses_title_metadata_and_never_penalizes_unlabelled_chunks() -> None:
    boost = TableBoost()
    anchors = parse_question("What was Cobalt net sales in 2023?")
    labelled = make_chunk(T2023, metadata={"company": "Alder Instruments"})
    assert score_chunk(anchors, labelled, BoostConfig()).components["entity"] < 0
    unlabelled = make_chunk(T2023, title="Annual report")
    assert score_chunk(anchors, unlabelled, BoostConfig()).components["entity"] == 0
    named = make_chunk(T2023, metadata={"company": "Cobalt Retail Group"})
    assert score_chunk(anchors, named, BoostConfig()).components["entity"] > 0
    assert boost.rerank("Cobalt net sales 2023", []) == []


def test_adjustment_is_bounded_and_deterministic() -> None:
    config = BoostConfig(max_boost=0.2, max_penalty=0.1)
    anchors = parse_question("What were Alder net sales in 2023 in millions?")
    good = score_chunk(anchors, make_chunk(T2023, metadata={"company": "Alder"}), config)
    bad = score_chunk(anchors, make_chunk(T2021 + "\n", metadata={"company": "Zed"}), config)
    assert good.total == pytest.approx(0.2) and bad.total >= -0.1 - 1e-9
    assert good == score_chunk(anchors, make_chunk(T2023, metadata={"company": "Alder"}), config)
    with pytest.raises(ValueError):
        BoostConfig(period=-1)


def test_rank_is_a_permutation_stable_on_ties() -> None:
    hits = [Hit(chunk=make_chunk("plain text", cid=str(i)), score=1.0) for i in range(4)]
    assert [h.chunk.id for h in TableBoost().rerank("anything", hits)] == ["0", "1", "2", "3"]
    shuffled = [hits[2], hits[0], hits[3], hits[1]]
    out = TableBoost().rerank("anything", shuffled, top_k=3)
    assert [h.chunk.id for h in out] == ["2", "0", "3"]


@pytest.fixture
def principal() -> Principal:
    return Principal(subject="u", tenant_id="demo", groups=["analysts"])


async def seeded_store() -> MemoryRetriever:
    store = MemoryRetriever()
    documents = [
        Document(
            id="fy21",
            tenant_id="demo",
            title="Alder 10-K 2021",
            text="Net sales and net income.\n\n" + T2021,
            source="urn:a",
            published_at=date(2022, 2, 1),
        ),
        Document(
            id="fy23",
            tenant_id="demo",
            title="Alder 10-K 2023",
            text="Net sales and net income.\n\n" + T2023,
            source="urn:b",
            published_at=date(2024, 2, 1),
        ),
        Document(
            id="secret",
            tenant_id="demo",
            title="Alder restricted 2023",
            text="Net sales 2023 net income.\n\n" + T2023,
            source="urn:c",
            published_at=date(2024, 2, 1),
            allowed_groups=["board"],
        ),
        Document(
            id="other-tenant",
            tenant_id="other",
            title="Alder 10-K 2023",
            text="Net sales 2023.\n\n" + T2023,
            source="urn:d",
            published_at=date(2024, 2, 1),
        ),
        Document(
            id="future",
            tenant_id="demo",
            title="Alder 10-K 2024",
            text="Net sales 2023 net income.\n\n" + T2023,
            source="urn:e",
            published_at=date(2025, 2, 1),
        ),
    ]
    for document in documents:
        await store.upsert(chunk_document(document))
    return store


async def test_retriever_preserves_acl_tenant_and_as_of(principal: Principal) -> None:
    wrapper = TableBoostRetriever(await seeded_store(), candidates=10)
    query = QueryRequest(question="net sales net income 2023", as_of=date(2024, 12, 31), top_k=5)
    hits = await wrapper.search(query, principal)
    assert {hit.chunk.document_id for hit in hits} == {"fy21", "fy23"}
    assert hits[0].chunk.document_id == "fy23"
    board = principal.model_copy(update={"groups": ["board"]})
    assert "secret" in {h.chunk.document_id for h in await wrapper.search(query, board)}


async def test_retriever_widens_then_truncates_and_voice_bypasses(principal: Principal) -> None:
    store = await seeded_store()
    wrapper = TableBoostRetriever(store, candidates=10)
    one = await wrapper.search(QueryRequest(question="net sales 2023", top_k=1), principal)
    assert len(one) == 1 and one[0].chunk.document_id in {"fy23", "future"}
    voice = QueryRequest(question="net sales 2023", profile=Profile.VOICE, top_k=2)
    assert await wrapper.search(voice, principal) == await store.search(voice, principal)


async def test_retriever_fails_closed_on_unauthorized_candidates(principal: Principal) -> None:
    class Leaky(MemoryRetriever):
        async def search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
            return [Hit(chunk=make_chunk(T2023, tenant="other"), score=1.0)]

    with pytest.raises(RuntimeError, match="Unauthorized"):
        await TableBoostRetriever(Leaky()).search(QueryRequest(question="net sales"), principal)
    with pytest.raises(ValueError):
        TableBoostRetriever(MemoryRetriever(), candidates=0)


async def test_retriever_delegates_lifecycle(principal: Principal) -> None:
    store = await seeded_store()
    wrapper = TableBoostRetriever(store)
    assert await wrapper.ready()
    assert await wrapper.update_document_acl("demo", "fy23", ["x"]) > 0
    assert await wrapper.delete_document("demo", "fy23") > 0
    assert wrapper.collectors() == []
    await wrapper.bootstrap()
    await wrapper.close()
