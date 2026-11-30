from decimal import Decimal

import pytest

from ledger_rag.reasoning.consistency import Candidate, decide
from ledger_rag.reasoning.verifier import (
    AnswerClaim,
    Fact,
    detect_scale,
    facts_from_table,
    facts_from_text,
    guard_candidates,
    parse_answer_claim,
    question_intent,
    verify_expression,
)

TABLE = [
    ["($ in millions)", "2022", "2021"],
    ["Revenue", "$ 1,200", "$ 1,000"],
    ["Operating expenses", "(450)", "(400)"],
    ["Operating margin", "18.5%", "17.0%"],
]
FACTS = facts_from_table(TABLE)
ASK = "What was the percentage change in revenue from 2021 to 2022?"


def codes(expression: str, *, question: str = ASK, answer: str | None = None) -> tuple[str, ...]:
    return verify_expression(expression, facts=FACTS, question=question, answer=answer).codes


def test_correct_percent_change_is_clean() -> None:
    report = verify_expression(
        "(1200 - 1000) / 1000 * 100", facts=FACTS, question=ASK, answer="20%"
    )
    assert report.ok and not report.diagnostics
    assert report.result is not None and report.result.dim == "percent"
    assert report.result.value == Decimal("20")


def test_table_facts_carry_scale_period_and_unit() -> None:
    revenue = [fact for fact in FACTS if fact.label == "Revenue"]
    assert {(fact.period, fact.scale, fact.value) for fact in revenue} == {
        ("2022", "million", Decimal("1200")),
        ("2021", "million", Decimal("1000")),
    }
    margin = next(fact for fact in FACTS if fact.label == "Operating margin")
    assert margin.unit == "percent" and margin.scale is None
    assert next(f for f in FACTS if f.value == -450).negative
    assert detect_scale("(in thousands, except per share)") == "thousand"
    assert detect_scale("USD $ in Billions") == "billion"
    assert detect_scale("no scale here") is None


def test_thousands_vs_millions_are_flagged() -> None:
    facts = [
        Fact(Decimal("5200"), "thousand", "currency", "Segment A"),
        Fact(Decimal("3100"), "million", "currency", "Segment B"),
    ]
    report = verify_expression("5200 + 3100", facts=facts, question="Total of both segments?")
    assert report.codes == ("scale_mix",) and not report.ok
    assert report.diagnostics[0].details == {"left": "thousand", "right": "million"}
    same = [Fact(Decimal("3100"), "thousand", "currency", "Segment B"), facts[0]]
    assert verify_expression("5200 + 3100", facts=same).ok


def test_ambiguous_literal_never_fires() -> None:
    facts = [
        Fact(Decimal("100"), "thousand", "currency", "A"),
        Fact(Decimal("100"), "million", "currency", "B"),
        Fact(Decimal("50"), "thousand", "currency", "C"),
    ]
    assert verify_expression("100 + 50", facts=facts).ok


def test_percentage_points_used_as_multiplier() -> None:
    assert "percent_decimal" in codes("1200 * 18.5")
    assert "percent_decimal" in codes("1200 / 18.5")
    assert codes("1200 * 18.5%") == ()  # FinQA executes 18.5% as 0.185
    assert codes("1200 * 18.5 / 100") == ()


def test_percent_and_fraction_mix() -> None:
    assert "percent_decimal_mix" in codes("18.5 + 2%")
    facts = [Fact(Decimal("25"), None, "bps", "Rate change"), Fact(Decimal("1.5"), None, "percent")]
    assert "bps_percent_mix" in verify_expression("25 + 1.5", facts=facts).codes
    assert "unit_mix" in codes("1200 + 18.5")


def test_yoy_denominator_inversion() -> None:
    assert codes("(1200 - 1000) / 1200") == ("yoy_denominator_inversion",)
    assert codes("(1200 - 1000) / 1000") == ()
    # A margin question (share of) legitimately divides by the later figure.
    assert codes("(1200 - 1000) / 1200", question="What share of 2022 revenue was the gain?") == ()


def test_reversed_period_order_and_growth_ratio_inversion() -> None:
    assert codes("(1000 - 1200) / 1000") == ("sign_flip",)
    inverted = codes("1000 / 1200 - 1")
    assert "yoy_denominator_inversion" in inverted
    assert codes("1200 / 1000 - 1") == ()


def test_change_answered_with_bare_ratio_is_warning_only() -> None:
    report = verify_expression("1200 / 1000", facts=FACTS, question=ASK)
    assert report.codes == ("change_not_computed",) and report.ok


def test_sign_flip_on_expense_literal() -> None:
    shown_positive = [Fact(Decimal("450"), "million", "currency", "Operating expenses")]
    negated = verify_expression("-450 + 1200", facts=shown_positive, question="Net of expenses?")
    assert negated.codes == ("sign_flip",) and negated.ok  # sign conventions vary: a warning
    # The filing shows (450); using +450 in a sum is the likelier slip and is a warning.
    plus = verify_expression("1200 + 450", facts=FACTS, question="Total?")
    assert plus.codes == ("sign_flip",) and plus.ok


def test_answer_sign_and_direction() -> None:
    assert "sign_flip" in codes("(1200 - 1000) / 1000 * 100", answer="-20%")
    assert "sign_flip" in codes("(1200 - 1000) / 1000 * 100", answer="Revenue decreased by 20%")
    assert codes("(1200 - 1000) / 1000 * 100", answer="Revenue increased by 20%") == ()
    # "decreased" with a positive magnitude is how a loss is stated when the program is old - new.
    assert (
        codes(
            "(1000 - 1200) / 1000 * 100",
            question="By what percent did revenue decrease?",
            answer="a 20% decrease",
        )
        == ("sign_flip",)  # still warns about the reversed minuend; the answer itself is fine
    )


def test_answer_scale_and_percent_mismatch() -> None:
    assert "percent_scale_mismatch" in codes("(1200 - 1000) / 1000", answer="0.2%")
    assert codes("(1200 - 1000) / 1000", answer="20%") == ()
    assert codes("(1200 - 1000) / 1000", answer="0.2") == ()
    assert "percent_scale_mismatch" in codes("(1200 - 1000) / 1000 * 100", answer="2000%")
    asked = "What was the revenue increase?"
    assert codes("1200 - 1000", question=asked, answer="$200 million") == ()
    assert codes("1200 - 1000", question=asked, answer="$200,000 thousand") == ()
    assert codes("1200 - 1000", question=asked, answer="$200 billion") == ("scale_mismatch",)
    assert "scale_mismatch" in codes("1200 - 1000", question=asked, answer="200000")
    assert codes("1200 - 1000", question=asked, answer="$117 million") == ("answer_mismatch",)


def test_unparseable_and_zero_division_report_structured_errors() -> None:
    report = verify_expression("revenue grew a lot", facts=FACTS)
    assert report.codes == ("unparseable_program",) and report.result is None
    zero = verify_expression("1200 / 0", facts=FACTS)
    assert zero.codes == ("division_by_zero",)


def test_dsl_program_and_table_rows() -> None:
    dsl = "subtract(1200, 1000), divide(#0, 1200)"
    assert "yoy_denominator_inversion" in codes(dsl)
    rows = verify_expression(
        'table_average("Revenue") * 2', facts=FACTS, question="Double the average revenue?"
    )
    assert rows.ok and rows.result is not None and rows.result.value == Decimal("2200")
    assert verify_expression('PROGRAM: table_sum("Nope")', facts=FACTS).result is None


def test_text_facts_and_claims() -> None:
    facts = facts_from_text(
        ["In 2022 revenue was $1,200 million.", "Margins fell 150 bps in 2021."]
    )
    assert Fact(Decimal("1200"), "million", "currency", period="2022") in facts
    assert any(fact.unit == "bps" and fact.period == "2021" for fact in facts)
    claim = parse_answer_claim("a $1.5 billion decrease")
    assert claim == AnswerClaim(Decimal("1.5"), "currency", "billion", "down")
    assert parse_answer_claim("20% and 30%") is None
    intent = question_intent("What percent of revenue was R&D?")
    assert intent.share_of and intent.asks_percent and not intent.asks_change


def test_report_serializes_without_text() -> None:
    report = verify_expression("(1200 - 1000) / 1200", facts=FACTS, question=ASK, answer="16.7%")
    payload = report.to_dict()
    assert payload["ok"] is False
    assert payload["diagnostics"][0]["code"] == "yoy_denominator_inversion"
    assert "Revenue" not in str(payload)


def test_guard_candidates_removes_bad_votes() -> None:
    samples = [
        Candidate("(1200 - 1000) / 1200", 0.1667),
        Candidate("(1200 - 1000) / 1200", 0.1667),
        Candidate("(1200 - 1000) / 1000", 0.2),
        Candidate(None, None, "parse"),
    ]
    assert decide(samples).value == pytest.approx(0.1667)
    guarded = guard_candidates(samples, facts=FACTS, question=ASK)
    assert [c.reason for c in guarded] == [
        "unit:yoy_denominator_inversion",
        "unit:yoy_denominator_inversion",
        "ok",
        "parse",
    ]
    assert decide(guarded).value == 0.2


def test_years_followed_by_punctuation_are_periods() -> None:
    facts = facts_from_text(["In 2022, revenue was $1,200 million."])
    assert facts and facts[0].period == "2022"
