import re
from datetime import date

import pytest

from ledger_rag.core.models import Chunk, Document, Hit, Principal, QueryRequest
from ledger_rag.ingestion.hierarchical import (
    META_BREADCRUMB,
    META_PARENT,
    META_SCALE,
    ExpansionBudget,
    HierarchicalConfig,
    InMemoryParentStore,
    ParentChildExpander,
    UnauthorizedEvidenceError,
    chunk_hierarchical,
)

FILING = """PART II

Item 7. Management's Discussion and Analysis

RESULTS OF OPERATIONS

Revenue increased 5 percent. The following table summarizes revenue (in millions):

| Segment | 2024 | 2023 |
|---|---|---|
| Cloud | 100 | 90 |
| Retail | 50 | 55 |
| Services | 20 | 18 |

Operating margin was 15 percent. Costs were stable.

Item 7A. Quantitative and Qualitative Disclosures About Market Risk

Interest rate exposure is limited. Hedges cover 40 percent of debt."""


def make_document(text: str = FILING, **update: object) -> Document:
    base = Document(
        id="ACME/2024/page_1.pdf",
        tenant_id="demo",
        title="ACME 10-K",
        text=text,
        source="urn:test",
        published_at=date(2025, 2, 1),
    )
    return base.model_copy(update=update)


def test_children_link_to_parents_with_breadcrumb_and_scale() -> None:
    result = chunk_hierarchical(make_document())
    parents = result.parent_map()
    assert result.children
    for child in result.children:
        assert child.metadata[META_PARENT] in parents
        assert child.metadata[META_BREADCRUMB].startswith("Part II > Item 7")
        assert child.index_text is not None
        assert child.metadata[META_BREADCRUMB] in child.index_text
    table = next(c for c in result.children if "| Segment" in c.text)
    assert table.metadata[META_BREADCRUMB].endswith(
        "Results of Operations > The following table summarizes revenue (in millions)"
    )
    assert table.metadata[META_SCALE] == "(in millions)"
    assert "Cloud | 2024: 100" in (table.index_text or "")
    parent = parents[table.metadata[META_PARENT]]
    assert parent.text.startswith("Part II > Item 7.")
    assert "(in millions)" in parent.text.split("\n\n")[0]
    # The next Item is a separate section with its own breadcrumb and no inherited scale.
    risk = [c for c in result.children if "Hedges" in c.text]
    assert risk and "Item 7A" in risk[0].metadata[META_BREADCRUMB]
    assert META_SCALE not in risk[0].metadata


def test_chunking_is_deterministic_and_ids_unique() -> None:
    first, second = chunk_hierarchical(make_document()), chunk_hierarchical(make_document())
    assert first == second
    ids = [c.id for c in [*first.parents, *first.children]]
    assert len(ids) == len(set(ids))


def test_tables_are_never_split_mid_row() -> None:
    rows = "\n".join(f"| Line item {i} | {i * 10} | {i * 9} |" for i in range(60))
    text = f"Item 7. MD&A\n\n(in thousands)\n\n| Item | 2024 | 2023 |\n|---|---|---|\n{rows}"
    config = HierarchicalConfig(child_chars=400, parent_chars=1000)
    result = chunk_hierarchical(make_document(text), config)
    expected = {f"| Line item {i} | {i * 10} | {i * 9} |" for i in range(60)}
    seen: set[str] = set()
    for chunk in [*result.parents, *result.children]:
        for line in chunk.text.splitlines():
            if line.startswith("| Line item"):
                assert line in expected
                seen.add(line)
        if "| Line item" in chunk.text:
            assert "| Item | 2024 | 2023 |" in chunk.text  # header repeats on every fragment
    assert seen == expected
    assert len(result.parents) > 1
    assert all(len(p.text) <= 1000 + 200 for p in result.parents)
    assert all(c.metadata[META_SCALE] == "(in thousands)" for c in result.children)


def test_small_table_stays_whole_in_one_parent_and_one_child() -> None:
    result = chunk_hierarchical(make_document())
    tables = [c for c in result.children if "| Segment" in c.text]
    assert len(tables) == 1
    assert tables[0].text.endswith(
        "| Segment | 2024 | 2023 |\n|---|---|---|\n| Cloud | 100 | 90 |"
        "\n| Retail | 50 | 55 |\n| Services | 20 | 18 |"
    )


def test_reserved_metadata_and_empty_documents_rejected() -> None:
    with pytest.raises(ValueError, match="reserved"):
        chunk_hierarchical(make_document(metadata={"parent_id": "x"}))
    with pytest.raises(ValueError):
        HierarchicalConfig(child_chars=10)
    with pytest.raises(ValueError, match="non-whitespace"):
        chunk_hierarchical(make_document("Item 7. Heading only"))


def test_document_metadata_and_acl_carry_to_all_chunks() -> None:
    doc = make_document(metadata={"company": "ACME"}, allowed_groups=["analysts"])
    result = chunk_hierarchical(doc)
    for chunk in [*result.parents, *result.children]:
        assert chunk.metadata["company"] == "ACME"
        assert chunk.allowed_groups == ["analysts"]
        assert chunk.document_version == doc.content_version


# --- Expander -----------------------------------------------------------------------


@pytest.fixture
def principal() -> Principal:
    return Principal(subject="u", tenant_id="demo", groups=[])


@pytest.fixture
def query() -> QueryRequest:
    return QueryRequest(question="Cloud revenue", as_of=date(2025, 3, 1))


def hits_for(children: list[Chunk]) -> list[Hit]:
    return [Hit(chunk=c, score=1.0 - i / 10) for i, c in enumerate(children)]


async def test_expander_dedups_children_of_same_parent(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    store = InMemoryParentStore(result.parents)
    expansion = await ParentChildExpander(store).expand(
        hits_for(result.children[:3]), query, principal
    )
    assert len(expansion.hits) == 1
    assert expansion.hits[0].chunk.id == result.children[0].metadata[META_PARENT]
    assert expansion.hits[0].score == 1.0
    assert expansion.report.parents_expanded == 1
    assert expansion.report.deduplicated == 2
    assert (
        "Cloud | 100" in expansion.hits[0].chunk.text
        or "| Cloud | 100 | 90 |" in expansion.hits[0].chunk.text
    )


async def test_expander_rechecks_parent_acl_and_as_of(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    child = result.children[0]
    store_parents = [p.model_copy(update={"allowed_groups": ["finance"]}) for p in result.parents]
    expansion = await ParentChildExpander(InMemoryParentStore(store_parents)).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    assert expansion.report.rejected_parents == 1
    assert expansion.hits[0].chunk.id == child.id  # falls back to the authorized child only
    assert "finance" not in expansion.hits[0].chunk.allowed_groups

    later = [p.model_copy(update={"published_at": date(2026, 1, 1)}) for p in result.parents]
    expansion = await ParentChildExpander(InMemoryParentStore(later)).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    assert expansion.report.rejected_parents == 1
    assert expansion.hits[0].chunk.id == child.id


async def test_expander_rejects_cross_tenant_and_cross_document_parents(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    child = result.children[0]
    other_doc = [p.model_copy(update={"document_id": "other"}) for p in result.parents]
    expansion = await ParentChildExpander(InMemoryParentStore(other_doc)).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    assert expansion.report.rejected_parents == 1
    foreign = [p.model_copy(update={"tenant_id": "rival"}) for p in result.parents]
    expansion = await ParentChildExpander(InMemoryParentStore(foreign)).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    assert expansion.report.missing_parents == 1  # the store is tenant scoped


async def test_expander_refuses_unauthorized_input_hits(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    secret = result.children[0].model_copy(update={"allowed_groups": ["finance"]})
    with pytest.raises(UnauthorizedEvidenceError):
        await ParentChildExpander(InMemoryParentStore(result.parents)).expand(
            [Hit(chunk=secret, score=1)], query, principal
        )


async def test_expander_enforces_budgets(principal: Principal, query: QueryRequest) -> None:
    rows = "\n".join(f"| Row {i} | {i} |" for i in range(40))
    text = (
        "Item 7. MD&A\n\nCommentary first. More commentary here.\n\n"
        f"| K | V |\n|---|---|\n{rows}\n\nClosing remarks."
    )
    result = chunk_hierarchical(
        make_document(text), HierarchicalConfig(child_chars=200, parent_chars=3000)
    )
    store = InMemoryParentStore(result.parents)
    child = result.children[-1]
    budget = ExpansionBudget(max_hits=2, max_chars=600, max_parent_chars=600)
    expansion = await ParentChildExpander(store, budget).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    (hit,) = expansion.hits
    assert len(hit.chunk.text) <= 600
    assert expansion.report.truncated == 1
    assert child.text.splitlines()[-1] in hit.chunk.text
    # Whole blocks only: no table row is cut.
    for line in hit.chunk.text.splitlines():
        if line.startswith("| Row"):
            assert line.endswith("|")
    tokens = ExpansionBudget(max_tokens=10).char_limit
    assert tokens == 40


async def test_expander_falls_back_to_child_when_parent_does_not_fit(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    store = InMemoryParentStore(result.parents)
    child = result.children[0]
    expansion = await ParentChildExpander(
        store, ExpansionBudget(max_chars=len(child.text), max_parent_chars=len(child.text) - 1)
    ).expand([Hit(chunk=child, score=1)], query, principal)
    assert [h.chunk.id for h in expansion.hits] == [child.id]


async def test_expander_passes_through_chunks_without_parent(
    principal: Principal, query: QueryRequest
) -> None:
    result = chunk_hierarchical(make_document())
    flat = result.parents[0]  # a parent has no parent_id: treated as a standalone chunk
    expansion = await ParentChildExpander(InMemoryParentStore()).expand(
        [Hit(chunk=flat, score=2.0), Hit(chunk=flat, score=1.0)], query, principal
    )
    assert len(expansion.hits) == 1 and expansion.report.deduplicated == 1


# --- Review regressions ---------------------------------------------------------------


def test_scale_and_section_survive_all_caps_subheadings() -> None:
    text = (
        "CONSOLIDATED BALANCE SHEETS\n(In millions)\n\nCURRENT ASSETS\n\n"
        "| Item | 2024 |\n|---|---|\n| Cash | 10 |\n\nTOTAL LIABILITIES\n\n"
        "| Item | 2024 |\n|---|---|\n| Debt | 5 |"
    )
    result = chunk_hierarchical(make_document(text))
    for child in result.children:
        assert child.metadata[META_SCALE] == "(in millions)"
        assert child.metadata[META_BREADCRUMB].startswith("Consolidated Balance Sheets > ")
    crumbs = {c.metadata[META_BREADCRUMB].split(" > ")[1] for c in result.children}
    assert crumbs == {"Current Assets", "Total Liabilities"}


def test_evidence_lines_are_never_swallowed_as_headings_or_scale_lines() -> None:
    lines = [
        "TOTAL NET REVENUE $ 1,234.5 $ 1,100.2",
        "Part II of this report discusses results, with sales of $394.3 billion in 2024.",
        "In millions of units, iPhone shipments grew 12% to 52.4 in 2024.",
    ]
    result = chunk_hierarchical(make_document("\n\n".join(lines)))
    body = "\n".join(c.text for c in result.children)
    for line in lines:
        assert line in body


async def test_window_keeps_the_retrieved_child_and_header(
    principal: Principal, query: QueryRequest
) -> None:
    table = "| K | V |\n|---|---|\n| Total | 100 |\n"
    text = (
        "Item 7. MD&A\n\n(in millions)\n\nFirst table.\n\n"
        + table
        + "| A | 1 |\n\n"
        + "Filler paragraph. " * 60
        + "\n\nSecond table.\n\n| K | V |\n|---|---|\n| Total | 100 |\n| B | 2 |"
    )
    result = chunk_hierarchical(
        make_document(text), HierarchicalConfig(child_chars=300, parent_chars=3000)
    )
    child = next(c for c in result.children if "| B | 2 |" in c.text)
    budget = ExpansionBudget(max_chars=700, max_parent_chars=700)
    expansion = await ParentChildExpander(InMemoryParentStore(result.parents), budget).expand(
        [Hit(chunk=child, score=1)], query, principal
    )
    (hit,) = expansion.hits
    body = child.text.partition("\n\n")[2]
    assert all(line in hit.chunk.text for line in body.splitlines())
    assert "(in millions)" in hit.chunk.text


def test_child_parent_text_is_only_its_own_text() -> None:
    result = chunk_hierarchical(make_document())
    assert all(c.parent_text == c.text for c in result.children)


# --- Adversarial audit regressions (E1-E5) ------------------------------------------


def test_oversized_table_header_is_rejected_not_repeated_per_row() -> None:  # E1
    header = "| " + " | ".join(f"Column {i:03d} " + "x" * 40 for i in range(120)) + " |"
    assert 6_000 <= len(header) < 8_000
    separator = "|" + "---|" * 120
    rows = "\n".join(f"| r{i} " + "| 1 " * 119 + "|" for i in range(100))
    text = f"Item 7. MD&A\n\n{header}\n{separator}\n{rows}"
    with pytest.raises(ValueError, match="header"):
        chunk_hierarchical(make_document(text))


def test_aggregate_output_budget_bounds_amplification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # E1
    result = chunk_hierarchical(make_document())
    rendered = sum(len(c.text) for c in [*result.parents, *result.children])
    assert rendered <= 8 * len(FILING) + 16_384
    monkeypatch.setattr("ledger_rag.ingestion.hierarchical.MAX_OUTPUT_SLACK", 0)
    monkeypatch.setattr("ledger_rag.ingestion.hierarchical.MAX_OUTPUT_FACTOR", 1)
    with pytest.raises(ValueError, match="aggregate"):
        chunk_hierarchical(make_document())
    monkeypatch.setattr("ledger_rag.ingestion.hierarchical.MAX_CHUNKS", 1)
    monkeypatch.setattr("ledger_rag.ingestion.hierarchical.MAX_OUTPUT_FACTOR", 100)
    with pytest.raises(ValueError, match="aggregate"):
        chunk_hierarchical(make_document())


def test_scale_exceptions_are_kept_verbatim_in_parents_and_children() -> None:  # E2
    unit = "(in millions, except per share amounts)"
    text = (
        f"Item 7. MD&A\n\n{unit}\n\n| Item | 2024 |\n|---|---|\n| Revenue | 100 |\n| EPS | 1.25 |"
    )
    result = chunk_hierarchical(make_document(text))
    for chunk in [*result.parents, *result.children]:
        assert unit in chunk.text
    assert all(c.metadata[META_SCALE] == "(in millions)" for c in result.children)
    assert all(unit in (c.index_text or "") for c in result.children)


def test_mixed_unit_tables_keep_their_own_unit_lines() -> None:  # E2
    first = "(in millions, except per share amounts)"
    second = "(in thousands, except share counts)"
    text = f"Item 7. MD&A\n\n{first}\n\n| A | 1 |\n| B | 2 |\n\n{second}\n\n| C | 3 |\n| D | 4 |"
    result = chunk_hierarchical(make_document(text))
    by_row = {
        row: c for c in result.children for row in ("| A | 1 |", "| C | 3 |") if row in c.text
    }
    assert first in by_row["| A | 1 |"].text and second not in by_row["| A | 1 |"].text
    assert second in by_row["| C | 3 |"].text and first not in by_row["| C | 3 |"].text
    assert by_row["| C | 3 |"].metadata[META_SCALE] == "(in thousands)"
    parents = {p.text for p in result.parents}
    assert any(first in p and "| A | 1 |" in p for p in parents)
    assert any(second in p and "| C | 3 |" in p for p in parents)


def test_every_child_is_independently_citable() -> None:  # E3
    text = "Item 7. MD&A\n\n(in millions, except per share amounts)\n\n" + " ".join(
        f"Segment {i} revenue was {i * 1000 + 123} for the year." for i in range(40)
    )
    result = chunk_hierarchical(make_document(text), HierarchicalConfig(child_chars=200))
    assert len(result.children) > 3
    for child in result.children:
        assert child.text.startswith("Item 7. MD&A\n(in millions, except per share amounts)\n\n")
        assert len(child.text) <= 200 + 40  # header overhead is charged to the budget


async def test_fallback_children_keep_section_and_units(
    principal: Principal, query: QueryRequest
) -> None:  # E3
    result = chunk_hierarchical(make_document())
    table = next(c for c in result.children if "| Segment" in c.text)
    denied = [p.model_copy(update={"allowed_groups": ["finance"]}) for p in result.parents]
    for parents in (InMemoryParentStore(), InMemoryParentStore(denied)):
        budget = ExpansionBudget(max_chars=len(table.text), max_parent_chars=len(table.text) - 1)
        expansion = await ParentChildExpander(parents, budget).expand(
            [Hit(chunk=table, score=1)], query, principal
        )
        (hit,) = expansion.hits
        assert hit.chunk.id == table.id
        assert "Item 7" in hit.chunk.text and "(in millions)" in hit.chunk.text


async def test_siblings_survive_when_parent_store_is_empty(
    principal: Principal, query: QueryRequest
) -> None:  # E4
    text = "Item 7. MD&A\n\n(in millions)\n\n" + " ".join(
        f"Fact {i} says revenue was {i * 11 + 100} in {2020 + i}." for i in range(30)
    )
    result = chunk_hierarchical(make_document(text), HierarchicalConfig(child_chars=200))
    assert len({c.metadata[META_PARENT] for c in result.children}) == 1
    chosen = result.children[:4]
    expansion = await ParentChildExpander(
        InMemoryParentStore(), ExpansionBudget(max_hits=10, max_chars=10_000)
    ).expand(hits_for(chosen), query, principal)
    assert [h.chunk.id for h in expansion.hits] == [c.id for c in chosen]
    assert expansion.report.missing_parents == 1 and expansion.report.deduplicated == 0
    capped = await ParentChildExpander(
        InMemoryParentStore(), ExpansionBudget(max_hits=2, max_chars=10_000)
    ).expand(hits_for(chosen), query, principal)
    assert [h.chunk.id for h in capped.hits] == [c.id for c in chosen[:2]]
    assert capped.report.over_budget == 2


async def test_window_dedups_only_covered_siblings(
    principal: Principal, query: QueryRequest
) -> None:  # E4
    filler = "Filler sentence about nothing in particular. " * 12
    text = (
        f"Item 7. MD&A\n\nFirst point has revenue 111.\n\n{filler}\n\n"
        f"{filler}\n\n{filler}\n\nLast point has revenue 999."
    )
    result = chunk_hierarchical(
        make_document(text), HierarchicalConfig(child_chars=200, parent_chars=3000)
    )
    first = next(c for c in result.children if "revenue 111" in c.text)
    last = next(c for c in result.children if "revenue 999" in c.text)
    budget = ExpansionBudget(max_chars=900, max_parent_chars=400)
    expansion = await ParentChildExpander(InMemoryParentStore(result.parents), budget).expand(
        [Hit(chunk=first, score=1.0), Hit(chunk=last, score=0.5)], query, principal
    )
    texts = [h.chunk.text for h in expansion.hits]
    assert any("revenue 111" in t for t in texts) and any("revenue 999" in t for t in texts)
    assert len(expansion.hits) == 2  # the window cannot hold both, so the sibling stands alone


NUMBERS = " ".join(f"{n}{n}{n}{n}56789" for n in range(1, 60))


def numeric_literals(text: str) -> set[str]:
    return set(re.findall(r"\d[\d,.]*\d|\d", text))


@pytest.mark.parametrize(("child", "parent"), [(120, 4000), (200, 200), (150, 400)])
def test_prose_splits_never_cut_numeric_literals(child: int, parent: int) -> None:  # E5
    text = f"Item 7. MD&A\n\nTotals were {NUMBERS} overall"
    result = chunk_hierarchical(
        make_document(text), HierarchicalConfig(child_chars=child, parent_chars=parent)
    )
    expected = numeric_literals(text)
    assert len(result.children) > 1
    for chunk in [*result.parents, *result.children]:
        assert numeric_literals(chunk.text) <= expected


def test_signs_currency_and_units_stay_with_their_numbers() -> None:  # E5
    filler = "word " * 20
    text = f"Item 7. MD&A\n\n{filler}$ 1,234 million {filler}- 56.7 % {filler}(1,5 ) {filler}"
    for limit in range(120, 160, 7):
        result = chunk_hierarchical(
            make_document(text), HierarchicalConfig(child_chars=limit, parent_chars=limit)
        )
        for chunk in [*result.parents, *result.children]:
            assert chunk.text.count("$") == chunk.text.count("$ 1,234 million")
            assert chunk.text.count("56.7") == chunk.text.count("- 56.7 %")


def test_over_limit_token_is_kept_whole() -> None:  # E5
    token = "9" * 400
    result = chunk_hierarchical(
        make_document(f"Item 7. MD&A\n\nIntro text. {token} tail"),
        HierarchicalConfig(child_chars=120, parent_chars=200),
    )
    assert any(token in c.text for c in result.children)
    assert all("9" * 401 not in c.text for c in result.children)
