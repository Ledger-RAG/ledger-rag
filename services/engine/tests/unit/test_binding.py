"""A reader's program on the evidence-bound calculator, and the sentence written from it."""

import pytest

from ledger_rag.generation.evidence import citation_errors
from ledger_rag.generation.verification import NumericPolicy, check_numbers
from ledger_rag.reasoning.binding import DECLINED, Binder, BindingError, Bound, BoundTask
from ledger_rag.reasoning.consistency import decide
from ledger_rag.reasoning.figures import read_passage
from ledger_rag.reasoning.grounding import Evidence
from ledger_rag.reasoning.solver import Problem
from ledger_rag.reasoning.statement import compose
from tests.unit.test_program import citation

STATEMENT = (
    "(in millions, except per share data)\n\n| | 2024 | 2023 | 2022 |\n|---|---|---|---|\n"
    "| Net sales | $ 9,100 | $ 8,750 | $ 9,350 |\n"
    "| Cost of sales | (5,200) | (5,100) | (5,600) |\n"
    "| Operating income | 1,365 | 1,260 | 1,400 |\n"
    "| Net income (loss) | (420) | 310 | 500 |\n"
    "| Net loss from discontinued operations | (30) | (50) | (40) |\n"
    "| Operating margin | 15.0% | 14.4% | 15.0% |\n"
    "| Diluted earnings per share | $ 1.05 | $ 1.13 | $ 1.21 |\n"
)
PROSE = (
    "In fiscal year 2024, revenue was USD 120 million, compared with USD 100 million in fiscal "
    "year 2023. The company had 5,200 employees at year end."
)
THOUSANDS = "(in thousands)\n\n| | 2024 |\n|---|---|\n| Capital expenditures | 250,000 |\n"
MILLIONS = "(in millions)\n\n| | 2024 |\n|---|---|\n| Net sales | 5,000 |\n"


def bind(question: str, program: str, *texts: str, companies: tuple[str, ...] = ()) -> Bound:
    citations = [citation(text, index) for index, text in enumerate(texts, 1)]
    names = companies or ("",) * len(texts)
    passages = [
        read_passage(source, question, company)
        for source, company in zip(citations, names, strict=True)
    ]
    bound = Binder(passages, question).bind(f"FACTS:\n- the figures\nPROGRAM: {program}")
    content = compose(bound)
    calculations = [bound.run.calculation] if bound.run else []
    checked = check_numbers(content, citations, calculations, NumericPolicy(), question)
    assert checked.unsupported == [], content
    assert citation_errors(content, citations) == []
    return bound


def answer(question: str, program: str, *texts: str, companies: tuple[str, ...] = ()) -> str:
    return compose(bind(question, program, *texts, companies=companies))


def rejected(question: str, program: str, *texts: str) -> str:
    with pytest.raises(BindingError) as error:
        bind(question, program, *texts)
    return error.value.reason


GROWTH = "By what percent did net sales grow from 2023 to 2024?"


@pytest.mark.parametrize(
    "program",
    [
        "(9100 - 8750) / 8750",
        "(9,100 - 8,750) / 8,750 * 100",
        "100 * (9100 - 8750) / 8750",
        "9100 / 8750 - 1",
        "(9100 / 8750 - 1) * 100",
        "(9100000000 - 8750000000) / 8750000000",
    ],
)
def test_every_way_to_write_growth_is_one_answer(program: str) -> None:
    bound = bind(GROWTH, program, STATEMENT)
    assert bound.key == bind(GROWTH, "(9100 - 8750) / 8750", STATEMENT).key
    assert compose(bound) == (
        "Net sales increased by 4%, from USD 8,750 million in 2023 to USD 9,100 million in 2024 "
        "[C1]."
    )
    assert bound.result is not None and bound.result.op == "percent_change"
    assert [operand.quote for operand in bound.result.operands] == ["8,750", "9,100"]
    assert bound.result.citation_ids == ["C1"]


@pytest.mark.parametrize(
    "question,program,expected",
    [
        (
            "How much did net sales change from 2022 to 2023?",
            "8750 - 9350",
            "Net sales decreased by USD 600 million, from USD 9,350 million in 2022 to USD 8,750 "
            "million in 2023 [C1].",
        ),
        (
            "What was the gross margin in 2024?",
            "(9100 - 5200) / 9100",
            "The result is 42.86%, calculated from net sales of USD 9,100 million in 2024 and "
            "cost of sales of 5,200 million in 2024 [C1].",
        ),
        (
            "What was the ratio of operating income to net sales in 2024?",
            "1365 / 9100",
            "The ratio of operating income of 1,365 million to net sales of USD 9,100 million in "
            "2024 was 0.15 [C1].",
        ),
        (
            "What percent of net sales was operating income in 2024?",
            "1365 / 9100 * 100",
            "Operating income of 1,365 million was 15% of net sales of USD 9,100 million in 2024 "
            "[C1].",
        ),
        (
            "By how much did the operating margin change from 2023 to 2024?",
            "15.0 - 14.4",
            "Operating margin increased by 0.60 percentage points, from 14.4% in 2023 to 15.0% in "
            "2024 [C1].",
        ),
        (
            "What were average net sales from 2022 to 2024?",
            "(9100 + 8750 + 9350) / 3",
            "Net sales averaged USD 9,066.67 million over 2022, 2023 and 2024 (USD 9,350 million, "
            "USD 8,750 million and USD 9,100 million) [C1].",
        ),
        (
            "What was the highest net sales figure?",
            'table_max("Net sales")',
            "Net sales were highest at USD 9,350 million in 2022, compared with USD 8,750 million "
            "in 2023 and USD 9,100 million in 2024 [C1].",
        ),
        (
            "How much was total cost of sales from 2022 to 2024?",
            'table_sum("Cost of sales")',
            "Cost of sales totaled 15,900 million over 2022, 2023 and 2024 (5,600 million, 5,100 "
            "million and 5,200 million) [C1].",
        ),
        (
            "How much did diluted earnings per share change in 2024?",
            "1.05 - 1.13",
            "Diluted earnings per share decreased by USD 0.08 per share, from USD 1.13 per share "
            "in 2023 to USD 1.05 per share in 2024 [C1].",
        ),
    ],
)
def test_results_carry_unit_scale_period_and_measure(
    question: str, program: str, expected: str
) -> None:
    assert answer(question, program, STATEMENT) == expected


@pytest.mark.parametrize(
    "question,program,expected",
    [
        (
            "Were net sales higher in 2024 than in 2023?",
            "9100 > 8750",
            "Yes: Net sales were USD 9,100 million in 2024, above USD 8,750 million in 2023 [C1].",
        ),
        (
            "Were net sales lower in 2024 than in 2023?",
            "9100 < 8750",
            "No: Net sales were USD 8,750 million in 2023, below USD 9,100 million in 2024 [C1].",
        ),
        (
            "Did net sales exceed $10 billion in 2024?",
            "9100 > 10",
            "No: Net sales were USD 9,100 million in 2024, below $10 billion [C1].",
        ),
        (
            "Did the operating margin exceed 14% in 2024?",
            "15.0% > 14%",
            "Yes: Operating margin was 15.0% in 2024, above 14% [C1].",
        ),
    ],
)
def test_yes_no_comparisons(question: str, program: str, expected: str) -> None:
    assert answer(question, program, STATEMENT) == expected


def test_a_loss_stays_a_loss() -> None:
    question = "How much did net income change from 2023 to 2024?"
    assert answer(question, "-420 - 310", STATEMENT) == (
        "Net income (loss) decreased by 730 million, from 310 million in 2023 to -420 million in "
        "2024 [C1]."
    )
    # "420" without the sign the statement prints would turn the loss into a profit.
    assert rejected(question, "420 - 310", STATEMENT) == "sign"
    assert rejected("Growth of net income in 2024?", "(-420 - 310) / 310", STATEMENT) == "sign"
    # Two losses are compared by their size, whether or not the reader copied the signs.
    smaller = (
        "Net loss from discontinued operations decreased by 40%, from 50 million in 2023 to 30 "
        "million in 2024 [C1]."
    )
    loss = "By what percent did the loss from discontinued operations change in 2024?"
    assert answer(loss, "(30 - 50) / 50", STATEMENT) == smaller
    assert answer(loss, "(-30 - -50) / -50", STATEMENT) == smaller


def test_growth_over_the_wrong_year_or_of_another_year_is_no_answer() -> None:
    assert rejected(GROWTH, "(8750 - 9100) / 9100", STATEMENT) == "period"
    assert rejected("What were net sales in 2024?", "9350", STATEMENT) == "period"


def test_a_table_in_thousands_and_one_in_millions_are_not_mixed_up() -> None:
    question = "What share of 2024 net sales was spent on capital expenditures?"
    expected = (
        "Capital expenditures of 250,000 thousand was 5% of net sales of 5,000 million in 2024 "
        "[C1][C2]."
    )
    assert answer(question, "250000 / 5000", THOUSANDS, MILLIONS) == expected
    # A reader that converts the units itself gets the same answer, not one 1,000 times off.
    assert answer(question, "250000 / (5000 * 1000)", THOUSANDS, MILLIONS) == expected
    assert answer(question, "250000 / 1000 / 5000 * 100", THOUSANDS, MILLIONS) == expected


def test_a_scale_that_no_table_states_is_not_assumed() -> None:
    bare = "| | 2024 | 2023 |\n|---|---|---|\n| Net sales | 9,100 | 8,750 |"
    assert answer("How much did net sales change in 2024?", "9100 - 8750", bare) == (
        "Net sales increased by 350, from 8,750 in 2023 to 9,100 in 2024 (scale not stated in "
        "the evidence) [C1]."
    )


def test_a_label_in_two_passages_is_never_merged_or_overwritten() -> None:
    restated = STATEMENT.replace("$ 9,350", "$ 9,300")
    question = "What were total net sales from 2022 to 2024?"
    assert rejected(question, 'table_sum("Net sales")', STATEMENT, restated) == "ambiguous"
    # The same table retrieved twice is one row, not two.
    assert "USD 27,200 million" in answer(question, 'table_sum("Net sales")', STATEMENT, STATEMENT)
    # A number that means one amount in one table and another in the next is not chosen between.
    thousands = "(in thousands)\n\n| | 2024 |\n|---|---|\n| Net sales | 5,000 |\n"
    assert rejected("What were net sales in 2024?", "5000", MILLIONS, thousands) == "ambiguous"


def test_an_aggregate_never_includes_a_total_or_change_column() -> None:
    table = (
        "(in millions)\n\n| | 2024 | 2023 | Change |\n|---|---|---|---|\n| Fees | 30 | 20 | 10 |"
    )
    assert rejected("What were total fees?", 'table_sum("Fees")', table) == "ambiguous"


def test_numbers_without_evidence_make_no_answer() -> None:
    question = "By what percent did revenue grow in 2024?"
    # A number only another tenant's documents hold never reaches the page, so it cannot bind.
    assert rejected(question, "(777 - 100) / 100", PROSE) == "unbound"
    assert rejected(question, "(120 - 100) / 100 + 50", PROSE) == "unbound"
    assert rejected(question, 'table_sum("Secret row")', STATEMENT) == "unbound"
    # The user's own number is an assumption, not a figure that answers.
    assert rejected("Was revenue 555 in 2024? How much?", "555", PROSE) == "unbound"


def test_a_question_number_is_named_as_an_assumption() -> None:
    question = "What would revenue be if it grew 10% on the 2024 figure?"
    expected = (
        "On the assumption of 10%, the result would be USD 132 million, calculated from revenue "
        "of USD 120 million in 2024 [C1]."
    )
    assert answer(question, "120 * (1 + 10%)", PROSE) == expected
    assert answer(question, "120 * (100 + 10) / 100", PROSE) == expected


@pytest.mark.parametrize(
    "program", ["(120 - 100) / (100 - 100)", "120 / (120 - 120)", "(120 - 120) / (120 - 120)"]
)
def test_division_by_zero_is_no_answer(program: str) -> None:
    assert rejected("How much revenue per unit?", program, PROSE) == "execution"


def test_amounts_and_ratios_do_not_mix() -> None:
    question = "How much was it in 2024?"
    assert rejected(question, "9100 + 15.0%", STATEMENT) == "units"
    assert rejected(question, "9100 * 100", STATEMENT) == "units"
    assert rejected(question, "15.0% / 9100", STATEMENT) == "units"


def test_a_stated_figure_keeps_the_words_of_its_sentence() -> None:
    bound = bind("How many employees does the company have?", "5200", PROSE)
    assert compose(bound) == "The company had 5,200 employees at year end [C1]."
    assert bound.run is None and bound.result is None
    assert answer("How much were net sales in 2024?", "9100", STATEMENT) == (
        "Net sales were USD 9,100 million in 2024 [C1]."
    )


def test_companies_are_named_and_never_treated_as_one_series() -> None:
    aurora = "In 2023, revenue was USD 100 million."
    borealis = "In 2024, revenue was USD 150 million."
    question = "By what percent does revenue differ between Aurora and Borealis?"
    names = ("Aurora Devices", "Borealis Corp")
    assert answer(question, "(150 - 100) / 100", aurora, borealis, companies=names) == (
        "Revenue of USD 150 million in 2024 (Borealis Corp) was 50% above revenue of USD 100 "
        "million in 2023 (Aurora Devices) [C1][C2]."
    )
    assert answer(
        question, "(150 - 100) / 100", aurora, borealis, companies=("Aurora Devices",) * 2
    ) == (
        "Revenue increased by 50%, from USD 100 million in 2023 to USD 150 million in 2024 "
        "(Aurora Devices) [C1][C2]."
    )


def test_replies_vote_with_their_value_and_a_decline_is_a_vote() -> None:
    passage = read_passage(citation(STATEMENT), GROWTH)
    task = BoundTask(Binder([passage], GROWTH), "system")
    problem = Problem("", GROWTH, (), (), ())
    evidence = Evidence.build([], (), GROWTH)

    def judge(*replies: str) -> str | float | None:
        return decide([task.judge(reply, problem, evidence) for reply in replies]).value

    growth, difference = "PROGRAM: (9100 - 8750) / 8750", "PROGRAM: 9100 - 8750"
    same_value = "PROGRAM: 9100 / 8750 - 1"
    assert judge(difference, growth, same_value) == bind(GROWTH, growth[9:], STATEMENT).key
    assert judge("NO_ANSWER", growth, "NO_ANSWER") == DECLINED
    assert judge("I think it was 4%.", growth, "PROGRAM: 1 +") is not None
    assert judge("I think it was 4%.", "PROGRAM: 777 - 8750") is None
    assert task.judge("PROGRAM: 777 - 8750", problem, evidence).reason == "unbound"
