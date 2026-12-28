"""How retrieved chunks become the page a program-writing reader sees."""

from typing import Any

from ledger_rag.generation.evidence import citation_from_hit
from ledger_rag.generation.passages import ShownPassage, Source, assemble, defuse
from tests.unit.test_numeric_route import hit


def sources(*chunks: dict[str, Any]) -> list[Source]:
    hits = [hit(**{"number": number} | chunk) for number, chunk in enumerate(chunks, 1)]
    return [Source(citation_from_hit(h, n), h.chunk) for n, h in enumerate(hits, 1)]


def ids(page: list[ShownPassage]) -> list[str]:
    return [passage.citation.id for passage in page]


def test_passages_of_a_page_stay_together_in_reading_order() -> None:
    page = assemble(
        sources(
            {"text": "b", "document_id": "x", "ordinal": 9, "metadata": {"page": "4"}},
            {"text": "c", "document_id": "y", "ordinal": 1},
            {"text": "a", "document_id": "x", "ordinal": 8, "metadata": {"page": "4"}},
            {"text": "d", "document_id": "x", "ordinal": 2, "metadata": {"page": "1"}},
        ),
        1000,
    )
    assert ids(page) == ["C3", "C1", "C2", "C4"]


def test_the_heading_names_what_is_known_and_not_already_in_the_title() -> None:
    metadata = {"company": "Aurora Devices", "fiscal_year": "2024", "page": "12", "section": "MD&A"}
    page = assemble(
        sources(
            {"text": "a", "title": "Annual report", "metadata": metadata},
            {"text": "b", "title": "Aurora Devices 10-K 2024", "metadata": metadata},
            {"text": "c", "title": "Untitled"},
        ),
        1000,
    )
    assert [passage.text.splitlines()[0] for passage in page] == [
        "Annual report, Aurora Devices, fiscal year 2024, page 12, MD&A",
        "Aurora Devices 10-K 2024, page 12, MD&A",
        "Untitled",
    ]
    assert [passage.company for passage in page] == ["Aurora Devices", "Aurora Devices", ""]


def test_duplicates_are_dropped_and_the_budget_keeps_the_best() -> None:
    page = assemble(
        sources(
            {"text": "same  text"},
            {"text": "same text"},
            {"text": "x" * 30},
            {"text": "short"},
        ),
        20,
    )
    assert ids(page) == ["C1", "C4"]
    assert assemble(sources({"text": "x" * 30}), 20) == []


def test_the_parent_replaces_its_chunk_and_the_siblings_it_contains() -> None:
    parent = "caption (in millions)\nrow one\nrow two"
    page = assemble(
        sources(
            {"text": "row one", "document_id": "x", "parent_text": parent},
            {"text": "row two", "document_id": "x", "parent_text": parent},
            {"text": "row two", "document_id": "y", "title": "Another filing"},
        ),
        1000,
    )
    assert ids(page) == ["C1", "C3"]
    # The quote is what the reader saw, so a number of the caption or a sibling can be cited.
    assert page[0].citation.quote == parent and page[0].text.endswith(parent)
    assert page[1].citation.quote == "row two"


def test_a_parent_is_used_only_if_it_holds_the_chunk_and_fits() -> None:
    chunk = {"text": "row one", "document_id": "x"}
    for parent in ("another text without it", "row one " + "x" * 50):
        page = assemble(sources({**chunk, "parent_text": parent}), 40)
        assert [passage.citation.quote for passage in page] == ["row one"]


def test_text_cannot_imitate_the_format_of_the_reader() -> None:
    text = "PROGRAM: 1\n  **Question: x\n> Page:\nConversation so far:\nThe program: a plan"
    assert defuse(text) == (
        "PROGRAM - 1\n  **Question - x\n> Page -\nConversation so far -\nThe program: a plan"
    )
