"""The answer reader and the comparisons both benchmark arms share."""

import pytest

from ledger_rag.core.models import Calculation, CalculationUnit
from ledger_rag.evaluation import figures


def read(answer: str, question: str = "What was it?") -> figures.Figure:
    return figures.read_text(answer, question)[0]


def correct(answer: str, gold: figures.Gold, question: str = "What was it?") -> bool:
    return figures.tolerant(read(answer, question), gold)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("5 million", True),
        ("$5,000,000", True),
        ("0.005 billion", True),
        ("5", True),  # As written in a table in millions.
        ("5 billion", False),
        ("5 thousand", False),
        ("6 million", False),
    ],
)
def test_scale_words_count(answer: str, expected: bool) -> None:
    gold = figures.gold_from("5", unit="USD million")
    assert correct(f"ANSWER: {answer}", gold) is expected


@pytest.mark.parametrize(
    ("stated", "program", "answer", "expected"),
    [
        ("93.5%", "0.935", "93.5%", True),
        ("93.5%", "0.935", "0.935", True),
        ("93.5%", "0.935", "93.5", True),
        ("93.5%", "0.935", "9.35%", False),
        ("24.69%", "24.691358", "24.7%", True),
        ("24.69%", "24.691358", "0.247", True),
        (None, "0.127", "12.7%", True),
        (None, "0.127", "12.7", False),
    ],
)
def test_percent_and_ratio_are_read_the_same_way(
    stated: str | None, program: str, answer: str, expected: bool
) -> None:
    assert correct(f"ANSWER: {answer}", figures.gold_from(program, stated=stated)) is expected


def test_gold_scale_comes_from_wording_question_or_evidence() -> None:
    worded = figures.gold_from("533000000.0", stated="['$533 million']")
    assert (worded.value, worded.scale) == (533, "million")
    assert correct("ANSWER: $533 million", worded)
    assert correct("ANSWER: 533,000,000", worded)
    assert not correct("ANSWER: 533 billion", worded)

    asked = figures.gold_from("1212", question="What was it, in millions?")
    assert asked.scale == "million"
    assert not correct("ANSWER: 1,212 billion", asked)

    table = "| ($ in thousands) | 2024 |\n|---|---|\n| Fees | 812 |"
    declared = figures.gold_from("812", scale_in_evidence=figures.evidence_scale(table))
    assert declared.scale == "thousand"
    assert correct("ANSWER: $812,000", declared)
    assert not correct("ANSWER: 812 million", declared)


def test_years_are_exact_and_other_numbers_within_one_percent() -> None:
    assert correct("ANSWER: 2019", figures.gold_from("2019.0"))
    assert not correct("ANSWER: 2018", figures.gold_from("2019.0"))
    assert correct("ANSWER: 100.9", figures.gold_from("100"))
    assert not correct("ANSWER: 102", figures.gold_from("100"))
    assert not correct("ANSWER: 24", figures.gold_from("-24"))


def test_the_text_reader_is_strict() -> None:
    assert read("Fees were $812 in fiscal 2024, as of March 31, 2024 [C1].").value == 812
    assert read("It happened in 2021 [C2].").value == 2021
    assert read("Fees rose from 700 to 812 [C1].").value is None
    assert read("Of the 98 million increase, 59 million was fuel [C1].").value is None
    stated = read("Of the 98 million increase, 59 million was fuel [C1].", "Share of 98 million?")
    assert (stated.value, stated.scale) == (59, "million")
    last = figures.read_text("I see 700 and 812.\nANSWER: 112", "Difference?")
    assert (last[0].value, last[1]) == (112, "answer_line")
    assert figures.read_text("The fee was 812 [C1].", "?")[1] == "text"


def test_text_golds() -> None:
    assert correct("Yes, margin expanded [C1].", figures.gold_from("yes"))
    assert not correct("ANSWER: no", figures.gold_from("yes"))
    assert correct("ANSWER: 2021-12-12", figures.gold_from("2021-12-12"))
    long = figures.gold_from("The company explained the change by pointing to several factors.")
    assert not long.scorable
    assert set(figures.scores(read("anything"), long).values()) == {None}


def calculation(result: str, **unit: str) -> Calculation:
    return Calculation(
        steps=[],
        result=result,
        citation_ids=[],
        unit=CalculationUnit(**unit) if unit else None,  # type: ignore[arg-type]
    )


def test_structured_results_are_read_in_their_unit() -> None:
    money = figures.read_calculation(
        calculation("533000000", kind="currency", scale="million", display="amount"), ""
    )
    assert (money.value, money.scale) == (533, "million")
    change = figures.read_calculation(calculation("12.6", kind="percent", display="percent"), "")
    assert (change.value, change.percent) == (12.6, True)
    share = figures.read_calculation(calculation("0.126", kind="ratio", display="percent"), "")
    assert share.value == pytest.approx(12.6) and share.percent
    flag = figures.read_calculation(calculation("yes", kind="unitless", display="boolean"), "")
    assert flag.word == "yes"


def test_official_comparisons_ignore_tolerance_and_scale() -> None:
    gold = figures.gold_from("0.1093504325", stated="10.94%")
    rounded = figures.scores(read("ANSWER: 10.94%"), gold)
    assert rounded["tolerant"] == 1 and rounded["official"] == 0


@pytest.mark.parametrize(
    "gold",
    [
        figures.gold_from("0.000009700000329800012"),
        figures.gold_from("0.6030612244897959", stated="60.3%"),
        figures.gold_from("-78.06"),
        figures.gold_from("206588.0"),
        figures.gold_from("533000000.0", stated="['$533 million']"),
        figures.gold_from("2019.0"),
        figures.gold_from("no"),
        figures.gold_from("2019-11-12"),
    ],
)
def test_a_perfect_answer_is_correct_in_both_answer_forms(gold: figures.Gold) -> None:
    text = figures.perfect(gold)
    assert correct(f"ANSWER: {text}", gold)
    assert correct(f"{text} [C1]", gold)


@pytest.mark.parametrize(
    ("value", "gold", "matches"),
    [
        (12.6, 0.126, True),  # percent against ratio
        (-5.0, 5_000_000.0, True),  # sign and scale are ignored
        (0.004, 0.009, True),  # both below epsilon
        (0.0, 5.0, False),
        (5.04, 5.0, True),
        (5.06, 5.0, False),
        (None, 5.0, False),
    ],
)
def test_number_match_follows_t2_ragbench(value: float | None, gold: float, matches: bool) -> None:
    assert figures.number_match(value, gold) is matches


@pytest.mark.parametrize("answer", ["ANSWER: 24% decrease", "Revenue decreased by 24% [C1]."])
def test_a_fall_in_words_is_the_negative_figure_in_every_arm(answer: str) -> None:
    figure, _ = figures.read_text(answer, "What was the percentage change in revenue?")
    fell = figures.Gold(-24, percent=True, raw=-0.24)
    rose = figures.Gold(24, percent=True, raw=0.24)
    assert figures.scores(figure, fell)["tolerant"] == 1
    assert figures.scores(figure, fell)["official"] == 1
    assert figures.scores(figure, rose)["tolerant"] == 0


def test_the_size_of_a_decrease_may_be_stated_without_its_sign() -> None:
    question = "What was the percentage decrease in revenue?"
    plain, _ = figures.read_text("ANSWER: 24%", question)
    fall = calculation("-24", kind="percent", display="percent")
    computed = figures.read_calculation(fall, question)
    for gold in (
        figures.Gold(-24, percent=True, raw=-0.24),
        figures.Gold(24, percent=True, raw=0.24),
    ):
        assert figures.tolerant(plain, gold) and figures.tolerant(computed, gold)
