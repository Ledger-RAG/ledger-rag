"""Golden renderings of validated answers for speech: words change, numbers never do."""

import random
import re

import pytest

from ledger_voice.spoken import spoken

GOLDEN = [
    (
        "Operating loss was (2.8)% versus (1.1)% a year earlier [C1].",
        "Operating loss was negative 2.8 percent versus negative 1.1 percent a year earlier.",
    ),
    (
        "Net income was $(1,234) million in Q4 FY2023 [C1].",
        "Net income was negative 1,234 million dollars in fourth quarter of fiscal year 2023.",
    ),
    ("Cash was ($5.2M) [C1].", "Cash was negative 5.2 million dollars."),
    ("Margin was (8%) [C1].", "Margin was negative 8 percent."),
    ("Revenue rose to $5 million (12%) [C1].", "Revenue rose to 5 million dollars, 12 percent."),
    (
        "Revenue was €4.5bn (USD 4.9bn) [C1].",
        "Revenue was 4.5 billion euros, 4.9 billion US dollars.",
    ),
    ("Revenue was $12.4M [C1].", "Revenue was 12.4 million dollars."),
    ("Assets were $1,000,000 [C1].", "Assets were 1,000,000 dollars."),
    ("Revenue was $391.0B in FY24, per the 10-K [C1].",
     "Revenue was 391.0 billion dollars in fiscal year 2024, per the 10 K."),
    ("Gross margin widened 120 bps [C1].", "Gross margin widened 120 basis points."),
    (
        "Leverage rose from 1.2x to 2.4x in 2023–2024 [C1].",
        "Leverage rose from 1.2 times to 2.4 times in 2023 to 2024.",
    ),
    ("Capex was $5-7 million [C1].", "Capex was 5 to 7 million dollars."),
    ("Capex was $5M–$7M [C1].", "Capex was 5 million dollars to 7 million dollars."),
    ("Growth of 10-12% [C1].", "Growth of 10 to 12 percent."),
    ("The change was -2.8% [C1].", "The change was negative 2.8 percent."),
    ("The change was −$3 million [C1].", "The change was negative 3 million dollars."),
    ("The change was -$3 million [C1].", "The change was negative 3 million dollars."),
    ("EPS was $6.13 [C1, C2].", "EPS was 6.13 dollars."),
    ("Revenue was USD 120 million [C1].", "Revenue was 120 million US dollars."),
    ("The period ended 2023-12-31 [C1].", "The period ended December 31, 2023."),
    ("Margin was > 20% and ~5% growth [C1].",
     "Margin was more than 20 percent and about 5 percent growth."),
    ("Revenue was $120M (2023) [C1].", "Revenue was 120 million dollars, 2023."),
    ("3M reported 120 - 100 = 20 [C1].", "3M reported 120 minus 100 equals 20."),
    (
        "| Year | Revenue |\n|---|---|\n| 2023 | $100M |\n| 2024 | $(120)M |\n\n[C1]",
        "2023: Revenue 100 million dollars. 2024: Revenue negative 120 million dollars.",
    ),
    (
        "- Revenue: $120M\n- Net income: $12M [C1]",
        "Revenue: 120 million dollars. Net income: 12 million dollars.",
    ),
    ("1. Revenue was $120M.\n2. Net income was $12M [C1].",
     "Revenue was 120 million dollars. Net income was 12 million dollars."),
    ("Net income was $ (1,234) [C1].", "Net income was negative 1,234 dollars."),
    ("Revenue (USD millions): 120.", "Revenue (USD millions): 120."),
    ("Sales grew in Q3-Q4 and FY2023–FY2024.",
     "Sales grew in third quarter to fourth quarter and fiscal year 2023 to fiscal year 2024."),
    # Codes and phone numbers are not ranges.
    ("ASC 606-10-25 applies; call 1-800-555-1234.", "ASC 606-10-25 applies; call 1-800-555-1234."),
]  # fmt: skip


@pytest.mark.parametrize(("source", "expected"), GOLDEN)
def test_golden_renderings(source: str, expected: str) -> None:
    assert spoken(source) == expected


def _digits(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", text)


@pytest.mark.parametrize("number", ["0.5", "7", "1,234", "1,000,000", "12.40", "391.0"])
@pytest.mark.parametrize(
    "template", ["{}", "${}", "${}M", "{}%", "USD {} billion", "{} bps", "{}x"]
)
def test_sign_and_magnitude_survive_rendering(number: str, template: str) -> None:
    amount = template.format(number)
    for source, negative in (
        (f"It was {amount}.", False),
        (f"It was -{amount}.", True),
        (f"It was −{amount}.", True),
    ):
        result = spoken(source)
        assert _digits(result) == [number], (source, result)
        assert ("negative" in result) is negative, (source, result)


# (source, exact speech). Sign, scale and meaning must survive.
FINANCIAL = [
    # Negatives in every notation.
    ("(1,234)", "negative 1,234"),
    ("Net income was (45).", "Net income was negative 45."),
    ("Tax benefit (45), net.", "Tax benefit negative 45, net."),
    ("$(120)M", "negative 120 million dollars"),
    ("$ (1,234)", "negative 1,234 dollars"),
    ("($ 1,234)", "negative 1,234 dollars"),
    ("-$5", "negative 5 dollars"),
    ("$-5 million", "negative 5 million dollars"),
    ("−5%", "negative 5 percent"),
    ("(5)%", "negative 5 percent"),
    ("(−5%)", "negative 5 percent"),
    ("The result was -($5) million.", "The result was negative 5 million dollars."),
    ("It was (5) million.", "It was negative 5 million."),
    ("The margin fell by (50 bps).", "The margin fell by negative 50 basis points."),
    ("The change was (25) bps.", "The change was negative 25 basis points."),
    ("Coverage was (2.5)x.", "Coverage was negative 2.5 times."),
    ("It lost (1,234 million USD).", "It lost negative 1,234 million US dollars."),
    ("Loss was -$.05 per share.", "Loss was negative .05 dollars per share."),
    ("Yield was .5%.", "Yield was .5 percent."),
    ("The loss was GBP (5) million.", "The loss was negative 5 million pounds."),
    ("The loss was -C$5 million.", "The loss was negative 5 million Canadian dollars."),
    ("The loss was (HK$12m).", "The loss was negative 12 million Hong Kong dollars."),
    # Years and period labels are labels, not amounts.
    ("Net income for 2024 (1,234) million.", "Net income for 2024 negative 1,234 million."),
    ("Net income 2024 (45).", "Net income 2024 negative 45."),
    (
        "Cash flow in FY2024 (45).",
        "Cash flow in fiscal year 2024 negative 45.",
    ),
    ("Q3 2024 (12.5)", "third quarter of 2024 negative 12.5"),
    (
        "In fiscal 2024 ($1,234) million was used.",
        "In fiscal 2024 negative 1,234 million dollars was used.",
    ),
    # Glosses stay positive; otherwise keep the minus.
    ("$1.2 billion (1,234 million)", "1.2 billion dollars, 1,234 million"),
    ("$3.5 billion ($3,500 million)", "3.5 billion dollars, 3,500 million dollars"),
    ("Sales were 4.5 billion euros (USD 4.9bn).",
     "Sales were 4.5 billion euros, 4.9 billion US dollars."),
    ("Income was $5 million ($4 million).",
     "Income was 5 million dollars, 4 million dollars."),
    ("Cash flow was 1,234 (2,345).", "Cash flow was 1,234 negative 2,345."),
    ("The effect was 12.5 (3.4) points.", "The effect was 12.5 negative 3.4 points."),
    ("Net interest of Tier 1 (2,500) million",
     "Net interest of Tier 1 negative 2,500 million"),
    ("Two drivers: (1) price and (2) volume.", "Two drivers: (1) price and (2) volume."),
    # Per share, basis points, multiples.
    ("EPS was $(0.45).", "EPS was negative 0.45 dollars."),
    ("EPS was $1.20/share.", "EPS was 1.20 dollars per share."),
    ("The spread was 150bps.", "The spread was 150 basis points."),
    ("Leverage was 3.5x.", "Leverage was 3.5 times."),
    # Ranges, and arithmetic.
    ("Margin guidance is 5% - 7%.", "Margin guidance is 5 percent to 7 percent."),
    ("Rates of 4.25% – 4.50%.", "Rates of 4.25 percent to 4.50 percent."),
    ("Rates of 4.25%—4.50%.", "Rates of 4.25 percent to 4.50 percent."),
    ("Guidance is $5 - $7 million.", "Guidance is 5 to 7 million dollars."),
    ("Guidance is $5 million - $7 million.",
     "Guidance is 5 million dollars to 7 million dollars."),
    ("Growth of 5 - 7%.", "Growth of 5 to 7 percent."),
    ("Growth of -5% - -3%.", "Growth of negative 5 percent to negative 3 percent."),
    ("Growth of (5)–(7)%.", "Growth of negative 5 to negative 7 percent."),
    ("120 - 100 = 20", "120 minus 100 equals 20"),
    ("120-100=20", "120 minus 100 equals 20"),
    ("120 - 100 - 5", "120 minus 100 minus 5"),
    ("10 + 5 - 3", "10 + 5 minus 3"),
    ("$5 million - 2024 guidance.", "5 million dollars, 2024 guidance."),
    ("FY2024 - $5 million.", "fiscal year 2024, 5 million dollars."),
    # Dates and periods.
    ("FY99 and FY00", "fiscal year 1999 and fiscal year 2000"),
    ("FY49 and FY50", "fiscal year 2049 and fiscal year 1950"),
    ("Q4'98 results", "fourth quarter of 1998 results"),
    ("Q1 2024 - Q3 2024", "first quarter of 2024 to third quarter of 2024"),
    ("2023 - 2024", "2023 to 2024"),
    ("2024-01-01 - 2024-03-31", "January 1, 2024 to March 31, 2024"),
    ("ASC 606-10-25 applies.", "ASC 606-10-25 applies."),
    ("$(1,234)-$(500)", "negative 1,234 to negative 500 dollars"),
    ("$(5)-(7) million", "negative 5 to negative 7 million dollars"),
    ("(1,234)–(2,345)", "negative 1,234 to negative 2,345"),
    ("Margin was –5%.", "Margin was negative 5 percent."),
    # Scales.
    ("$1.5 bn", "1.5 billion dollars"),
    ("$1.5 BN", "1.5 billion dollars"),
    ("€2 mn", "2 million euros"),
    ("£3 mm", "3 million pounds"),
    ("$4 tn", "4 trillion dollars"),
    ("£5 k", "5 thousand pounds"),
    ("€6 m", "6 million euros"),
    ("$7 B", "7 billion dollars"),
    ("-€8MM", "negative 8 million euros"),
    ("$9 Million", "9 million dollars"),
    ("a $5-million charge", "a 5 million dollars charge"),
    ("Sales of 1.5 bn.", "Sales of 1.5 billion."),
    ("It ran 5 m and 3M rose.", "It ran 5 m and 3M rose."),
    # Tables.
    (
        "| | 2024 | 2023 |\n|---|---|---|\n| Net income | (1,234) | 500 |",
        "Net income: 2024 negative 1,234, 2023 500.",
    ),
    (
        "| Metric | Q4 2024 |\n|---|---|\n| Net income | (45) |",
        "Net income: fourth quarter of 2024 negative 45.",
    ),
    (
        "| (in millions) | 2024 | 2023 |\n|---|---|---|\n| Net loss | (1,234) | 500 |",
        "Amounts in millions. Net loss: 2024 negative 1,234, 2023 500.",
    ),
    (
        "| ($ in millions) | 2024 |\n|---|---|\n| Revenue | 500 |\n| Margin | (2.8)% |\n"
        "| EPS | $(0.45) |",
        "Amounts in millions of dollars, excluding percentages, ratios and per-share or "
        "per-unit figures. Revenue: 2024 500. Margin: 2024 negative 2.8 percent. "
        "EPS: 2024 negative 0.45 dollars.",
    ),
    (
        "| Year | Revenue ($M) |\n|---|---|\n| 2024 | (5) |",
        "Amounts in millions of dollars. 2024: Revenue negative 5.",
    ),
    (
        "| Item | 2024 (in thousands) | 2023 (in millions) |\n|---|---|---|\n| Cash | 5 | 6 |",
        "2024 in thousands. 2023 in millions. Cash: 2024 5, 2023 6.",
    ),
    (
        "(in millions, except per share data)\n| | 2024 |\n|---|---|\n| Revenue | 9 |",
        "Amounts in millions, except per share data. Revenue: 2024 9.",
    ),
    (
        "Results (€ in billions):\n\n| | 2024 |\n|---|---|\n| Revenue | 9 |",
        "Results: Amounts in billions of euros. Revenue: 2024 9.",
    ),
    (
        "| (USD million) | 2024 |\n|---|---|\n| Revenue | 9 |",
        "Amounts in millions of US dollars. Revenue: 2024 9.",
    ),
    (
        "| Metric (₹ crore) | 2024 |\n|---|---|\n| Revenue | 9 |",
        "Metric (₹ crore). Revenue: 2024 9.",
    ),
    (
        "| | 2024 (1) |\n|---|---|\n| Revenue (2) | (5) |",
        "Revenue: 2024 negative 5.",
    ),
    (
        "In millions.\n| | 2024 |\n|---|---|\n| Cash | 5 |\n| Other | — |",
        "Amounts in millions. Cash: 2024 5. Other.",
    ),
]  # fmt: skip


@pytest.mark.parametrize(("source", "expected"), FINANCIAL)
def test_financial_phrases(source: str, expected: str) -> None:
    assert spoken(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "Sales rose from $120 million in 2023 to $150 million in 2024 (25%).",
            "Sales rose from 120 million dollars in 2023 to 150 million dollars in 2024, "
            "25 percent.",
        ),
        (
            "Services was the largest segment ($96 billion) and grew 13%.",
            "Services was the largest segment, 96 billion dollars, and grew 13 percent.",
        ),
        (
            "Key figures are revenue ($150 million) and margin (25%).",
            "Key figures are revenue, 150 million dollars, and margin, 25 percent.",
        ),
        ("Revenue ($150 million), margin 25%.", "Revenue, 150 million dollars, margin 25 percent."),
        # Accounting negatives keep their sign, also inside sentences.
        (
            "Net income was $30 million in 2023 and ($120 million) in 2024.",
            "Net income was 30 million dollars in 2023 and negative 120 million dollars in 2024.",
        ),
        (
            "Growth was 12% in 2023 and (3%) in 2024.",
            "Growth was 12 percent in 2023 and negative 3 percent in 2024.",
        ),
        ("Net income totaled ($120 million).", "Net income totaled negative 120 million dollars."),
        (
            "It was $5 million compared with ($120 million).",
            "It was 5 million dollars compared with negative 120 million dollars.",
        ),
        (
            "Net income: 2023 $30 million, 2024 ($120 million)",
            "Net income: 2023 30 million dollars, 2024 negative 120 million dollars",
        ),
        ("Net income ($120 million)", "Net income negative 120 million dollars"),
        ("Net income was ($120 million).", "Net income was negative 120 million dollars."),
        ("Net income: (3.2%)", "Net income: negative 3.2 percent"),
        ("Net margin (3.2%)", "Net margin negative 3.2 percent"),
        ("Sales grew (3.2)% in 2024.", "Sales grew negative 3.2 percent in 2024."),
        ("Income fell to $(120) million.", "Income fell to negative 120 million dollars."),
        ("Net loss 2024 ($1,234)", "Net loss 2024 negative 1,234 dollars"),
    ],
)
def test_remarks_in_a_sentence(source: str, expected: str) -> None:
    assert spoken(source) == expected


_NEGATIVE = ["-{c}{n}{s}", "−{c}{n}{s}", "({c}{n}{s})", "{c}({n}){s}", "{c} ({n}{s})"]
_POSITIVE = ["{c}{n}{s}"]
_SCALE_WORDS = {
    "": "", "k": "thousand", " k": "thousand", "m": "million", " mn": "million",
    "MM": "million", " bn": "billion", "B": "billion", " tn": "trillion",
    " million": "million", " billion": "billion",
}  # fmt: skip
# Mid-sentence, "($5 million)" is a remark and not a negative (test_remarks_in_a_sentence).
_SENTENCE = "Net income for 2024 {} was reported."
_CONTEXTS = [
    "It was {}.",
    _SENTENCE,
    "Total: {}.",
    "| | 2024 |\n|---|---|\n| Net income | {} |",
    "| Metric | Q4 2024 |\n|---|---|\n| Net income | {} |",
]


def test_random_amounts_keep_sign_digits_and_scale() -> None:
    rng = random.Random(20261228)
    for _ in range(3000):
        number = f"{rng.randint(1, 10 ** rng.randint(1, 7)):,}"
        if rng.random() < 0.3:
            number += f".{rng.randint(0, 99):02}"
        currency = rng.choice(["$", "€", "£", "US$"])
        scale = rng.choice(list(_SCALE_WORDS))
        negative = rng.random() < 0.6
        notation = rng.choice(_NEGATIVE if negative else _POSITIVE)
        amount = notation.format(c=currency, n=number, s=scale)
        context = rng.choice(_CONTEXTS)
        if context == _SENTENCE and notation == "({c}{n}{s})":
            continue
        source = context.format(amount)

        result = spoken(source)

        assert ("negative" in result) is negative, (source, result)
        assert number in _digits(result), (source, result)
        word = _SCALE_WORDS[scale]
        found = re.findall(r"\b(?:thousand|million|billion|trillion)\b", result)
        assert found == ([word] if word else []), (source, result)
        assert not re.search(r"[$€£()|−]", result), (source, result)
