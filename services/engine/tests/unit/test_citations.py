from datetime import date

import pytest

from ledger_rag.core.models import Citation
from ledger_rag.generation.citations import citation_coverage, normalize_markers, segments
from ledger_rag.generation.evidence import citation_errors, validate_citations


def cites(count: int = 2) -> list[Citation]:
    return [
        Citation(
            id=f"C{index}",
            document_id=f"d{index}",
            source="urn:test",
            title="Fictional 10-K",
            published_at=date(2025, 2, 1),
            quote="Revenue was USD 120 million in 2024.",
        )
        for index in range(1, count + 1)
    ]


@pytest.mark.parametrize(
    "written,normal",
    [
        ("Revenue rose [C1, C2].", "Revenue rose [C1][C2]."),
        ("Revenue rose [C1; c2].", "Revenue rose [C1][C2]."),
        ("Revenue rose [C1 and C2].", "Revenue rose [C1][C2]."),
        ("Revenue rose [C1-C2].", "Revenue rose [C1][C2]."),
        ("Revenue rose [c1].", "Revenue rose [C1]."),
        ("Revenue rose [[C1]].", "Revenue rose [C1]."),
        ("Revenue rose (C1).", "Revenue rose [C1]."),
        ("Revenue rose (Source: C1, C2).", "Revenue rose [C1][C2]."),
        ("Revenue rose \u3010C1\u3011.", "Revenue rose [C1]."),
        ("Revenue rose \u3010C1\u2020L3\u3011.", "Revenue rose [C1]."),
        ("Revenue rose [Source: C1].", "Revenue rose [C1]."),
        ("Revenue rose [C1](https://made.up/link).", "Revenue rose [C1]."),
        ("Revenue rose.\nSource: C1", "Revenue rose.\nSource: [C1]"),
        ("Revenue rose [1].", "Revenue rose [C1]."),
        ("Revenue rose [1, 2].", "Revenue rose [C1][C2]."),
        # Ordinary text, or evidence that does not exist, is left alone.
        ("Class (C9) notes rose [C1].", "Class (C9) notes rose [C1]."),
        ("Note [2] applies [C1].", "Note [2] applies [C1]."),
        ("Revenue rose [7].", "Revenue rose [7]."),
        ("Revenue rose [C1, C9].", "Revenue rose [C1][C9]."),
    ],
)
def test_equivalent_marker_spellings(written: str, normal: str) -> None:
    assert normalize_markers(written, {"C1", "C2"}) == normal


@pytest.mark.parametrize(
    "content",
    [
        "Here is the comparison:\n\n- 2024: $120 million [C1]\n- 2025: $150 million [C1]",
        "Revenue by year [C1]:\n\n- 2024: $120 million\n- 2025: $150 million",
        "## Revenue\n\nRevenue was $120 million in 2024 [C1].",
        "**Revenue in 2024**\n\nRevenue was $120 million [C1].",
        "### Net sales by region (2024 vs. 2023)\n\nNet sales rose [C1].",
        "**Cost of goods sold, year ended December 2024**\n\nCosts rose [C1].",
        "**Net sales (in millions)**\n\nNet sales rose [C1].",
        "Revenue was $120 million.\n\nSource: [C1]",
        "Revenue was $120 million.\n\n[C1]",
        "(in millions)\n\n| Year | Revenue |\n|---|---|\n| 2024 | $120 [C1] |",
        "Revenue was $120 million [C1].\n\n---\n\nThis is not financial advice.",
        "Revenue was $120 million [C1].\n\nLet me know if you need more detail.",
    ],
)
def test_text_without_facts_needs_no_marker(content: str) -> None:
    assert citation_errors(content, cites()) == []
    assert validate_citations(content, cites())[0] == content


@pytest.mark.parametrize(
    "content,error",
    [
        ("Revenue was $120 million [C1].\n\nIn short, revenue was up.", "uncited_paragraph"),
        ("Revenue was $120 million [C1].\n\nMargin was 15%.", "uncited_paragraph"),
        ("Fact [C1]\n\nUncited paragraph", "uncited_paragraph"),
        ("Fact [C1]\n\nHowever, this excludes discontinued operations.", "uncited_paragraph"),
        # A heading or courtesy line may not smuggle in a claim.
        ("## Revenue doubled\n\nRevenue was $120 million [C1].", "uncited_paragraph"),
        ("## Margin 15%\n\nRevenue was $120 million [C1].", "uncited_paragraph"),
        ("**Auditors found material fraud**\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("## Company faces imminent bankruptcy\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("**Net income: $2050 million**\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("**Dividend: ten dollars per share**\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("**Dividends ended in 2024**\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("## Company sold in 2024\n\nRevenue rose [C1].", "uncited_paragraph"),
        ("**Aurora**\n\nRevenue rose [C1].", "uncited_paragraph"),
        (
            "Fact [C1]\n\nLet me know whether to sell because the company committed fraud",
            "uncited_paragraph",
        ),
        (
            "The information the CEO hid is not in this financial statement advice.\n\nFact [C1]",
            "uncited_paragraph",
        ),
        ("Fact [C1]\n\nLet me know if 15% margin helps.", "uncited_paragraph"),
        ("Please note that this company is bankrupt.\n\nFact [C1]", "uncited_paragraph"),
        ("Here is why:\n\nCosts fell.\n\nFact [C1]", "uncited_paragraph"),
        ("Fact [C1][C9]", "unknown_citation_marker"),
        ("Revenue was $120 million.", "no_citation_marker"),
    ],
)
def test_claims_still_need_a_known_marker(content: str, error: str) -> None:
    assert error in citation_errors(content, cites())
    assert validate_citations(content, cites()) == ("", [])


def test_segments_inherit_from_their_block_and_skip_headings() -> None:
    content = "## Summary\n\nBy year [C2]:\n\n- 2024: $120 million\n- 2025: $150 million"
    parts = segments(content)
    assert [(part.text, part.citation_ids) for part in parts] == [
        ("By year [C2]:", frozenset({"C2"})),
        ("- 2024: $120 million", frozenset({"C2"})),
        ("- 2025: $150 million", frozenset({"C2"})),
    ]
    assert all(content[part.start :].startswith(part.text) for part in parts)
    assert citation_coverage("## Revenue\n\nRevenue rose [C1].") == 1.0


def test_a_heading_may_name_the_company_of_the_evidence() -> None:
    titled = [cites()[0].model_copy(update={"title": "Aurora Holdings 10-K 2024"})]
    assert citation_errors("**Aurora Holdings**\n\nRevenue rose [C1].", titled) == []
    assert citation_errors("**Aurora Holdings bankrupt**\n\nRevenue rose [C1].", titled) == [
        "uncited_paragraph"
    ]
