"""Which questions take the program-of-thought route (``planning.analysis``)."""

import pytest

from ledger_rag.planning.analysis import asks_for_calculation

NUMERIC = [
    "How much did revenue increase from 2023 to 2024?",
    "By what percent did net sales grow in fiscal 2024?",
    "What was the percentage change in operating income between 2022 and 2023?",
    "What is the growth rate of cloud revenue?",
    "What was the operating margin in 2024?",
    "What is the debt to equity ratio for 2023?",
    "What share of total revenue came from services in 2022?",
    "What was average inventory over 2021, 2022 and 2023?",
    "What is the sum of interest expense and income taxes in 2020?",
    "What was the total of all lease payments due after 2025?",
    "What was the difference between basic and diluted EPS in 2024?",
    "How many employees did the company have at year end?",
    "How much cash was on hand at December 31, 2024?",
    "What would revenue be if it grew 10% on 2024 levels?",
    "Did revenue grow in 2024?",
    "Was net income higher in 2023 than in 2022?",
    "Were operating expenses lower than $500 million in 2024?",
    "Is the current ratio above 1.2?",
    "Did free cash flow exceed capital expenditures in 2024?",
    "Has long-term debt declined since 2021?",
    "revenue growth 2024",
    "What percentage of total market risk is comprised of equity?",
    "What was the percentage change in deferred policy acquisition costs?",
    "What is the difference in lease payments between the two subsidiaries?",
    "What is the ROI of an investment in the S&P 500 index from 2006 to 2009?",
    "What is the rate of return of an investment in the index?",
    "What was the average risk-free interest rate over the three years?",
    "What is the decline from current future minimum lease payments to the following year?",
    "Calculate the year-over-year change in gross profit.",
    "What is 15% of 2024 revenue?",
    "In what year was capex the highest, and how much more was it than in 2020?",
]

NOT_NUMERIC = [
    "What was revenue in 2024?",
    "What are the main risk factors?",
    "Why did revenue decline in 2023?",
    "What drove the increase in operating expenses?",
    "Explain the change in revenue recognition policy.",
    "What changed in the risk factors in 2024?",
    "Summarize the liquidity discussion for 2024.",
    "Who is the chief financial officer?",
    "Describe the decrease in gross margin and its causes.",
    "What were the reasons for the change in net income?",
    "When does the credit facility mature?",
    "What is the company's risk management policy?",
    "What strategy does management follow for growth?",
    "Does the company hedge its foreign currency exposure?",
    "Is the company exposed to higher interest rates?",
    "Was there a change in auditor?",
    "Which segments does the company report?",
    "How does management expect growth to develop?",
    "Compare revenue reporting in 2024 and 2025.",
    "What was the revenue growth in 2024 and what drove it?",
    "Tell me how the company is doing",
    "",
]


@pytest.mark.parametrize("question", NUMERIC)
def test_figures_and_calculations_take_the_numeric_route(question: str) -> None:
    assert asks_for_calculation(question)


@pytest.mark.parametrize("question", NOT_NUMERIC)
def test_lookups_and_narrative_questions_keep_the_current_path(question: str) -> None:
    assert not asks_for_calculation(question)


def test_a_follow_up_takes_the_operation_of_the_previous_question() -> None:
    previous = "By what percent did revenue grow in 2023?"
    assert asks_for_calculation("And in 2024?", previous)
    assert asks_for_calculation("What about Aurora Devices?", previous)
    assert not asks_for_calculation("And in 2024?", "What was revenue in 2023?")
    assert not asks_for_calculation("And in 2024?")
    # A new question stands on its own.
    assert not asks_for_calculation("What are the main risk factors?", previous)
    assert not asks_for_calculation("And why did it fall?", previous)
