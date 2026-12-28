from datetime import date
from decimal import Decimal

import pytest

from ledger_rag.core.models import Citation
from ledger_rag.generation.program import evidence_numbers
from ledger_rag.generation.scale import is_scale_note, question_scale, scale_note


def citation(text: str, title: str = "Fictional 10-K") -> Citation:
    return Citation(
        id="C1",
        document_id="d",
        source="urn:test",
        title=title,
        published_at=date(2025, 2, 1),
        quote=text,
    )


def absolute(text: str, number: str, title: str = "Fictional 10-K") -> str | None:
    """Absolute value of ``number``; None when the passage leaves its scale open."""
    [mention] = [m for m in evidence_numbers(citation(text, title)) if m.text == number]
    return None if mention.basis in {"unknown", "either"} else f"{mention.absolute.normalize():f}"


@pytest.mark.parametrize(
    "caption,expected",
    [
        ("(in millions)", "391035000000"),
        ("( in millions )", "391035000000"),
        ("(In thousands, except share and per share data)", "391035000"),
        ("(Millions)", "391035000000"),
        ("(MILLIONS, EXCEPT PER COMMON SHARE DATA)", "391035000000"),
        ("(Dollars in thousands)", "391035000"),
        ("(Unaudited; in Millions Except Per Share Figures)", "391035000000"),
        ("$ in millions", "391035000000"),
        ("$ and shares in millions, except per share amounts", "391035000000"),
        ("In millions, except per share amounts", "391035000000"),
        ("($000s)", "391035000"),
        ("(US$m)", "391035000000"),
        ("(millions of dollars)", "391035000000"),
        ("Year Ended December 31 (Millions, except per share amounts)", "391035000000"),
        ("The following table presents selected highlights (in millions):", "391035000000"),
        ("Dollar amounts in the tables are presented in thousands.", "391035000"),
        # Not declarations of a scale.
        ("Consolidated statements of operations", None),
        ("We serve customers in millions of homes.", None),
        ("Revenue grew by $5 million in the period (see Note 5).", None),
    ],
)
def test_captions_scale_the_table_below(caption: str, expected: str | None) -> None:
    table = "| Item | 2024 | 2023 |\n|---|---|---|\n| Net sales | $391,035 | $383,285 |"
    assert absolute(f"{caption}\n{table}", "$391,035") == expected
    assert absolute(f"{caption}\n\nNet sales    391,035   383,285", "391,035") == expected


def test_declaration_scope() -> None:
    columns = (
        "| Segment | Revenue ($M) | Backlog ($ thousands) | Growth % | Stores |\n"
        "|---|---|---|---|---|\n| Cloud | 5,100 | 7,300 | 12 | 40 |"
    )
    assert absolute(columns, "5,100") == "5100000000"
    assert absolute(columns, "7,300") == "7300000"
    assert absolute(columns, "12") == "12"
    assert absolute(columns, "40") == "40"
    corner = (
        "in millions | 2015 | 2014\nnet sales | 2012 | 1987\nsubscribers (in thousands) | 90 | 80"
    )
    assert absolute(corner, "2015") == "2015"  # A header year is a label ...
    assert absolute(corner, "2012") == "2012000000"  # ... the same digits in a row are a value.
    assert absolute(corner, "90") == "90000"
    assert absolute(
        "Net sales | 391,035 | 383,285", "391,035", "Income statement (in millions)"
    ) == ("391035000000")
    # Prose after the table ends the caption's reach.
    after = "(in millions)\nNet sales | 391,035\n\nOur results were strong this year.\n\nCash | 70"
    assert absolute(after, "391,035") == "391035000000" and absolute(after, "70") is None


def test_rows_that_are_never_scaled() -> None:
    text = (
        "(in millions, except number of shares, which are reflected in thousands, and per-share "
        "amounts)\n| | 2024 | 2023 |\n|---|---|---|\n| Net income | 93,736 | 96,995 |\n"
        "| Earnings per share: | | |\n| Basic | $6.11 | $6.16 |\n| Diluted | 6.08 | 6.13 |\n"
        "| Shares used in computing earnings per share: | | |\n"
        "| Basic | 15,343,783 | 15,744,231 |\n"
        "| Effective tax rate | 24.1 | 14.7 |\n| Employees | 164,000 | 161,000 |\n"
        "| Total operating expenses | 57,467 | 54,847 |"
    )
    assert absolute(text, "93,736") == "93736000000"
    assert absolute(text, "$6.11") == "6.11" and absolute(text, "6.08") == "6.08"
    assert absolute(text, "15,343,783") == "15343783000"
    assert absolute(text, "24.1") == "24.1" and absolute(text, "164,000") == "164000"
    assert absolute(text, "57,467") == "57467000000"
    excepted = (
        "(in millions, except share and per share data)\nWeighted average shares | 15,343,783"
    )
    assert absolute(excepted, "15,343,783") == "15343783"


def test_one_cell_per_line_layout() -> None:
    text = (
        "Consolidated Statement of Income\n(Millions)\n2018\n2017\nNet sales\n$32,765\n$31,657\n"
        "Interest expense, net\n207\n144\nEarnings per share - diluted\n8.89\n7.93"
    )
    assert absolute(text, "$32,765") == "32765000000"
    assert absolute(text, "207") == "207000000"
    assert absolute(text, "8.89") == "8.89" and absolute(text, "2018") == "2018"


def test_prose_series_and_inline_notes() -> None:
    assert absolute("Costs rose from $120 to $150 million.", "$120") == "120000000"
    assert absolute("Net sales were 391,035 (in millions).", "391,035") == "391035000000"
    assert absolute("Cash was $500 at year end.", "$500") == "500"
    assert absolute("Net sales were 391,035 in 2024.", "391,035") is None


def test_note_for_the_model() -> None:
    def note(text: str) -> str | None:
        return scale_note(evidence_numbers(citation(text)))

    assert note("(in millions)\nNet sales | 391,035") == (
        "millions (not per-share, per-unit, percent or count rows)"
    )
    assert note("Net sales | 391,035 | 383,285") == "not stated"
    assert note("Region | Sales ($M) | Orders (thousands)\nEMEA | 1,200 | 340") == (
        "varies by row or column: thousands, millions"
    )
    assert note("Revenue was USD 120 million in 2024.") is None


def test_notes_and_questions() -> None:
    assert is_scale_note("(in millions)") and is_scale_note("All amounts in thousands.")
    assert not is_scale_note("Revenue in millions of homes doubled")
    assert not is_scale_note("Revenue was 5 (in millions)")
    assert question_scale("What is net AR (in USD millions)?") == "million"
    assert question_scale("How many homes, and by how many millions did it grow?") is None


def test_a_bracketed_percentage_is_negative_only_alone_in_a_table_cell() -> None:
    table = "| | 2024 | 2023 |\n|---|---|---|\n| Growth | (4.8%) | 7.5% |\n| Tax | 31 (5.2%) | 30 |"
    values = [mention.value for mention in evidence_numbers(citation(table)) if mention.unit]
    assert values == [Decimal("-4.8"), Decimal("7.5"), Decimal("5.2")]
    prose = evidence_numbers(citation("Revenue fell $20 million (4.8%)."))
    assert prose[-1].value == Decimal("4.8")
