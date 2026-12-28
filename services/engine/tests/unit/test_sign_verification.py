"""A number may not change sides of zero between the evidence and the answer."""

import time

import pytest

from ledger_rag.generation.program import run_program
from ledger_rag.generation.verification import NumericPolicy, check_numbers
from tests.unit.test_program import citation, ev, program

STATEMENT = (
    "(in millions)\n\n| | 2024 | 2023 |\n|---|---|---|\n"
    "| Revenue | 5,000 | 5,250 |\n"
    "| Cost of sales | (3,000) | (2,900) |\n"
    "| Interest income | (20) | (15) |\n"
    "| Net income (loss) | (1,234) | 800 |\n"
    "| Net loss from discontinued operations | (45) | 60 |\n"
    "| Net income attributable to parent | 700 | 650 |\n"
    "| Net cash provided by (used in) investing activities | (410) | 95 |\n"
    "| Net cash used in financing activities | 330 | 290 |\n"
    "| Operating margin | (5.2)% | 4.1% |\n"
    "| Change in revenue | (4.8%) | 7.5% |\n"
    "| Increase in inventories | (77) | (66) |\n"
)


def row(label: str, value: str) -> str:
    return f"| (in millions) | 2024 |\n|---|---|\n| {label} | {value} |"


def unsupported(answer: str, evidence: str) -> list[str]:
    return check_numbers(f"{answer} [C1]", [citation(evidence)], [], NumericPolicy()).unsupported


@pytest.mark.parametrize(
    "answer,evidence",
    [
        # Losses, in words or with a sign.
        ("Net loss was $1,234 million.", STATEMENT),
        ("The company had a net loss of $1,234 million in 2024.", STATEMENT),
        ("It reported a $1,234 million net loss.", STATEMENT),
        ("Net income was negative $1,234 million.", STATEMENT),
        ("Net income was -$1,234 million.", STATEMENT),
        ("Net income (loss) was $(1,234) million in 2024.", STATEMENT),
        ("The bottom line was a loss of about $1,234 million.", STATEMENT),
        ("Net income swung from $800 million to a net loss of $1,234 million.", STATEMENT),
        ("Net income of $800 million turned into a loss of $1,234 million.", STATEMENT),
        ("Losses reached $1,234 million, against net income of $800 million in 2023.", STATEMENT),
        ("Net loss from discontinued operations narrowed to $45 million.", STATEMENT),
        (
            "The loss from discontinued operations narrowed from $60 million to $45 million.",
            STATEMENT,
        ),
        ("Net loss widened to $60 million.", "Net loss widened to $60 million from $45 million."),
        ("Net loss was $5 million.", "The company lost money: net loss of $(5) million."),
        ("The deficit was $12 million.", "Total deficit | (12) million"),
        # Profits.
        ("Net income attributable to parent was $700 million.", STATEMENT),
        ("Net income, excluding a one-time loss, was $700 million.", STATEMENT),
        (
            "Despite the loss in Europe, operating income was $30 million.",
            "Operating income was $30 million.",
        ),
        ("Earnings rose to $30 million.", "Net income increased to $30 million."),
        # Changes.
        ("Revenue decreased by 5%.", "Revenue decreased 5% in 2024."),
        ("Revenue decreased by 4.8%.", STATEMENT),
        ("Revenue fell 4.8% in 2024.", STATEMENT),
        ("Revenue was 4.8% lower.", STATEMENT),
        ("There was a 4.8% year-over-year decline in revenue.", STATEMENT),
        ("The change in revenue was -4.8%.", STATEMENT),
        ("Revenue saw a decline of $20 million.", "Revenue declined by $20 million."),
        ("Revenue was down $20 million, or 5%.", "Revenue was down $20 million (5%)."),
        (
            "Net income decreased by $20 million to $80 million.",
            "Net income decreased $20 million to $80 million.",
        ),
        ("The decrease in net income was $20 million.", "Net income decreased by $20 million."),
        ("A decrease in net income of $20 million was reported.", "Net income fell $20 million."),
        (
            "Net income was $80 million, down 20% from 2023.",
            "Net income fell 20% to $80 million in 2024.",
        ),
        ("Net loss decreased by 40%.", "Net loss: 300 against 500, an improvement of 40%."),
        ("Expenses were reduced by $15 million.", "Cost reductions of $15 million were achieved."),
        ("Revenue grew 7.5% in 2023.", STATEMENT),
        (
            "Revenue increased from $100 million to $120 million.",
            "Revenue was $120 million, compared with $100 million.",
        ),
        (
            "The decrease in sales led to operating income of $30 million.",
            "Operating income was $30 million.",
        ),
        # Cash flows.
        ("Investing activities used $410 million of cash.", STATEMENT),
        ("Net cash used in investing activities was $410 million.", STATEMENT),
        ("There was a cash outflow of $410 million for investing.", STATEMENT),
        ("Investing cash flow was negative $410 million.", STATEMENT),
        ("Net cash provided by investing activities was $95 million in 2023.", STATEMENT),
        ("Net cash used in financing activities was $330 million.", STATEMENT),
        # Parentheses that are layout.
        ("Cost of sales was $3,000 million.", STATEMENT),
        ("Interest income was $20 million.", STATEMENT),
        ("Inventories increased by $77 million.", STATEMENT),
        (
            "Income tax expense was $40 million.",
            "| (in millions) | 2024 |\n|---|---|\n| Income tax expense (benefit) | 40 |",
        ),
        (
            "The income tax benefit was $40 million.",
            "| (in millions) | 2024 |\n|---|---|\n| Income tax expense (benefit) | (40) |",
        ),
        (
            "The allowance for loan losses was $9 million.",
            "| (in millions) | 2024 |\n|---|---|\n| Allowance for loan losses | 9 |",
        ),
        ("Operating margin was -5.2%.", STATEMENT),
        ("Operating margin was negative 5.2% in 2024.", STATEMENT),
        ("Operating margin fell to 4.1%.", STATEMENT),
        (
            "Net income fell to $80 million from $100 million.",
            "Net income was $80 million compared to $100 million.",
        ),
        (
            "The company's losses decreased by $15 million to $45 million.",
            "Net loss decreased by $15 million to $45 million.",
        ),
        ("The loss shrank by $15 million.", "Net loss improved by $15 million."),
        ("Operating loss was reduced by $15 million.", "Operating loss decreased $15 million."),
        (
            "Revenue decreased $20 million while net income increased $5 million.",
            "Revenue decreased $20 million. Net income increased $5 million.",
        ),
        ("Revenue, which had grown 7.5% in 2023, declined 4.8% in 2024.", STATEMENT),
        ("After growing 7.5% in 2023, revenue shrank by 4.8%.", STATEMENT),
        ("Revenue went from growth of 7.5% to a contraction of 4.8%.", STATEMENT),
        ("Revenue declined 4.8% to $5,000 million.", STATEMENT),
        (
            "The company recorded an impairment loss of $30 million.",
            row("Goodwill impairment", "30"),
        ),
        (
            "Impairment losses were $30 million.",
            "Impairment charges of $30 million were recognised.",
        ),
        ("Provision for credit losses was $30 million.", row("Provision for credit losses", "30")),
        (
            "Net charge-offs were $30 million, and provision for loan losses was $40 million.",
            "Net charge-offs $30 million; provision for loan losses $40 million.",
        ),
        (
            "Foreign exchange losses reduced operating income by $12 million.",
            "Foreign currency reduced operating income by $12 million.",
        ),
        (
            "Currency reduced revenue by $12 million.",
            "The unfavorable currency impact was $12 million.",
        ),
        (
            "Lower costs increased operating income by $12 million.",
            "Cost reductions of $12 million benefited operating income.",
        ),
        (
            "Net income was lower by $12 million due to higher taxes.",
            "Higher taxes reduced net income by $12 million.",
        ),
        ("Higher taxes of $12 million reduced net income.", "Taxes increased by $12 million."),
        ("Shares repurchased totaled $500 million.", row("Repurchases of common stock", "(500)")),
        ("The company paid $500 million in dividends.", row("Dividends paid", "(500)")),
        ("Cash decreased by $500 million during the year.", row("Net change in cash", "(500)")),
        (
            "The net decrease in cash was $500 million.",
            row("Net increase (decrease) in cash", "(500)"),
        ),
        ("Net cash used was $500 million.", row("Net cash from operating activities", "(500)")),
        (
            "Operating activities consumed $500 million.",
            row("Net cash from operating activities", "(500)"),
        ),
        (
            "The company burned $500 million in cash flow from operations.",
            row("Net cash from operating activities", "(500)"),
        ),
        ("Free cash flow was an outflow of $500 million.", row("Free cash flow", "(500)")),
        ("Other expense, net was $12 million.", row("Other income (expense), net", "(12)")),
        ("Net interest expense was $12 million.", row("Interest income (expense), net", "(12)")),
        (
            "Diluted loss per share was $0.45.",
            "| | 2024 |\n|---|---|\n| Diluted earnings (loss) per share | $(0.45) |",
        ),
        (
            "The company lost $0.45 per share.",
            "| | 2024 |\n|---|---|\n| Diluted earnings (loss) per share | $(0.45) |",
        ),
        (
            "EPS was -$0.45.",
            "| | 2024 |\n|---|---|\n| Diluted earnings (loss) per share | $(0.45) |",
        ),
        ("It lost $1,234 million.", STATEMENT),
        ("The company was unprofitable, losing $1,234 million in 2024.", STATEMENT),
        ("Net income deteriorated to a $1,234 million loss.", STATEMENT),
        ("Net income decreased from $800 million to -$1,234 million.", STATEMENT),
        ("Net income decreased from $800 million to $(1,234) million.", STATEMENT),
        (
            "Gross margin declined 120 basis points to 38%.",
            "Gross margin was 38%, down 120 basis points.",
        ),
        (
            "Gross margin contracted by 1.2 percentage points.",
            "Gross margin fell 1.2 percentage points.",
        ),
        (
            "Prices rose 5%, offset by a 3% decline in volume.",
            "Volume declined 3% and prices increased 5%.",
        ),
        (
            "Revenue increased 5%, partly offset by currency headwinds of 2%.",
            "Revenue grew 5%; currency reduced growth by 2%.",
        ),
        ("Accumulated deficit was $900 million.", row("Accumulated deficit", "(900)")),
        (
            "Accumulated deficit was $900 million.",
            row("Retained earnings (accumulated deficit)", "(900)"),
        ),
        (
            "Total liabilities were $900 million and the net loss was $5 million.",
            "Total liabilities $900 million. Net loss $5 million.",
        ),
        (
            "The segment's operating result was -$5 million, versus $3 million a year earlier.",
            "Segment operating loss was $5 million versus operating income of $3 million.",
        ),
        ("Tax benefit increased net income by $5 million.", "Income tax benefit of $5 million."),
        (
            "A gain of $5 million on the sale of property was recognised.",
            row("(Gain) loss on sale of property", "(5)"),
        ),
        ("Working capital changes used $5 million.", row("Changes in working capital", "(5)")),
        (
            "Organic growth was 3%, while reported revenue fell 2%.",
            "Revenue decreased 2%. Organic growth of 3%.",
        ),
        ("Net loss margin was 10%.", "| | 2024 |\n|---|---|\n| Net margin | (10)% |"),
        (
            "Revenue was $391 million, a decrease of $109 million, or 21.8%, from 2023.",
            "Revenue decreased $109 million, or 21.8%, to $391 million.",
        ),
        (
            "The unemployment rate rose to 4.2%.",
            "Unemployment rate, monthly observation: 4.2 percent.",
        ),
        ("Revenue grew by 5% less than expected.", "Revenue grew 5% less than expected."),
        (
            "Net income excluding the $30 million loss on the divestiture was $90 million.",
            "Loss on divestiture was $30 million. Adjusted net income was $90 million.",
        ),
        (
            "Net income was $90 million after a $30 million loss on the divestiture.",
            "Loss on divestiture was $30 million. Net income was $90 million.",
        ),
        (
            "Losses in Europe were offset by $90 million of profit in Asia.",
            "Asia profit was $90 million.",
        ),
        (
            "Net income was reduced by losses of $30 million.",
            "Losses of $30 million were recorded.",
        ),
        (
            "Inventory write-downs lowered gross profit by $30 million.",
            "Inventory write-downs were $30 million.",
        ),
        (
            "Net debt decreased by $30 million to $200 million.",
            "Net debt was $200 million, $30 million lower than last year.",
        ),
        (
            "Net income increased by $30 million, reversing a decline of $10 million in 2023.",
            "Net income increased $30 million in 2024 and declined $10 million in 2023.",
        ),
    ],
)
def test_correct_wording_of_a_sign_is_supported(answer: str, evidence: str) -> None:
    assert unsupported(answer, evidence) == []


@pytest.mark.parametrize(
    "answer,evidence",
    [
        ("Net income was $1,234 million.", STATEMENT),
        ("The company earned net income of $1,234 million in 2024.", STATEMENT),
        ("It reported a $1,234 million profit.", STATEMENT),
        ("Net income (loss) was $1,234 million.", STATEMENT),
        ("Earnings came in at $1,234 million.", STATEMENT),
        ("Net loss was $700 million.", STATEMENT),
        ("The parent made a loss of $700 million.", STATEMENT),
        ("Net income attributable to parent was $(700) million.", STATEMENT),
        ("Net income was $5 million.", "The net loss was $5 million."),
        ("Net income was $5 million.", "It ended with a loss of $(5) million."),
        ("Net loss was $5 million.", "Net income was $5 million."),
        ("Net profit was $45 million from discontinued operations.", STATEMENT),
        ("Revenue increased by 4.8%.", STATEMENT),
        ("Revenue grew 4.8%.", STATEMENT),
        ("The change in revenue was 4.8%.", STATEMENT),
        ("Revenue growth was 4.8%.", STATEMENT),
        ("Revenue decreased by 7.5% in 2023.", STATEMENT),
        ("Revenue rose by $20 million.", "Revenue declined by $20 million."),
        ("Revenue declined by $20 million.", "Revenue rose by $20 million."),
        ("Revenue was 5% higher.", "Revenue decreased 5% in 2024."),
        ("There was an increase in net income of $20 million.", "Net income fell $20 million."),
        ("Net cash provided by investing activities was $410 million.", STATEMENT),
        ("Investing cash flow was $410 million.", STATEMENT),
        ("There was an inflow of $410 million.", STATEMENT),
        ("Financing activities provided cash flow of $330 million.", STATEMENT),
        ("Cash used in investing activities was $95 million in 2023.", STATEMENT),
        ("Operating margin was 5.2%.", STATEMENT),
        ("Operating margin was -4.1% in 2023.", STATEMENT),
        ("The company earned $1,234 million.", STATEMENT),
        ("Profit of $1,234 million was recorded.", STATEMENT),
        (
            "Diluted earnings per share were $0.45.",
            "| | 2024 |\n|---|---|\n| Diluted earnings (loss) per share | $(0.45) |",
        ),
        ("Free cash flow was $500 million.", row("Free cash flow", "(500)")),
        ("Net income rose to $1,234 million.", STATEMENT),
        ("Cash increased by $500 million.", row("Net change in cash", "(500)")),
        ("Sales grew by about 4.8% in 2024.", STATEMENT),
        ("Net income increased $20 million.", "Net income decreased by $20 million, or 5%."),
        ("Gross margin expanded 120 basis points.", "Gross margin was 38%, down 120 basis points."),
    ],
)
def test_a_number_on_the_wrong_side_of_zero_is_unsupported(answer: str, evidence: str) -> None:
    assert len(unsupported(answer, evidence)) == 1


def test_a_calculated_change_supports_only_its_own_direction() -> None:
    evidence = "Revenue was $95 million in 2024 and $100 million in 2023."
    cites = [citation(evidence)]
    change = run_program(
        program(("percent_change", [ev("$100 million"), ev("$95 million")])), cites
    )
    # A difference may be written either way round, so its order proves no direction.
    difference = run_program(program(("subtract", [ev("$95 million"), ev("$100 million")])), cites)

    def rejected(answer: str) -> list[str]:
        calculations = [change, difference]
        return check_numbers(f"{answer} [C1]", cites, calculations, NumericPolicy()).unsupported

    assert rejected("Revenue decreased by 5%.") == []
    assert rejected("Revenue was 5% lower, a decline of $5 million.") == []
    assert rejected("The change was -5%.") == []
    assert rejected("Revenue changed by 5%.") == []
    assert rejected("Revenue increased by 5%.") == ["5%"]
    assert rejected("Revenue growth was 5%.") == ["5%"]


def test_a_negative_quotient_is_not_a_positive_margin() -> None:
    evidence = "Net loss was $(10) million on revenue of $100 million."
    cites = [citation(evidence)]
    margin = run_program(program(("divide", [ev("$(10) million"), ev("$100 million")])), cites)

    def rejected(answer: str) -> list[str]:
        return check_numbers(f"{answer} [C1]", cites, [margin], NumericPolicy()).unsupported

    assert rejected("Net margin was -10%.") == []
    assert rejected("The net loss was 10% of revenue.") == []
    assert rejected("Net margin was 10%.") == ["10%"]


def test_signs_are_read_in_linear_time() -> None:
    evidence = "Net income " + "increased by $1,234,567 million, or 5%, " * 2000
    started = time.perf_counter()
    assert unsupported("Net income decreased by $9,999 million.", evidence)
    assert unsupported("Net income decreased by $1,234,567 million.", evidence)
    assert time.perf_counter() - started < 5
