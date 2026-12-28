"""The final figure of an answer, and whether it matches a gold answer.

One reader and one set of comparisons for every arm of a comparison:

- A figure comes from the shipped ``Answer.calculation`` when there is one, otherwise from
  the text: the last ``ANSWER:`` line if there is one, else the whole answer. The text reader
  is strict: several different figures, after setting aside years and figures the question
  already states, are no figure at all. "Decreased by 24%" is read as -24%.
- ``tolerant`` (ours): within 1% (years exactly). A question about a decrease accepts its
  size with or without the minus sign. Scale words count when the gold states a
  scale, so 5 million is not 5 billion; a gold without a stated scale also accepts the number
  as written. A percentage gold accepts "12.6%", "12.6" or the ratio 0.126.
- ``official``, ``pot`` and ``lenient``: the vendored FinQA comparisons on the number as
  written (an explicit percentage is divided by 100). They ignore scale words.
- ``number_match``: T2-RAGBench's metric, within 1% after dropping the sign and any power of
  ten. It accepts -5 million for 5 billion, so it is only for comparison with that benchmark.

``perfect`` writes a correct answer the way a person would (rounded, with its unit), which
gives the highest score each metric can reach on a set of questions.
"""

import math
import re
from dataclasses import dataclass, replace
from decimal import Decimal

from ledger_rag.core.models import Calculation
from ledger_rag.evaluation.official import finqa as official
from ledger_rag.evaluation.scoring import normalize_text, parse_structured
from ledger_rag.generation.citations import MARKER
from ledger_rag.generation.polarity import polarity
from ledger_rag.generation.program import NumberMention, extract_numbers
from ledger_rag.generation.scale import MULTIPLIERS, ScaleWord, annotate

METRICS = ("tolerant", "official", "pot", "lenient", "number_match")
REL_TOL = 0.01
SHORT_ANSWER_CHARS = 40
_SCALE_WORD = re.compile(r"\b(thousand|million|billion|trillion)s?\b", re.I)
_ASKED_SCALE = re.compile(
    r"\bin\s+(?:(?:USD|US\$|\$|U\.S\. dollars?)\s*)?(thousand|million|billion|trillion)s\b", re.I
)
_PERCENT_UNITS = frozenset({"percent", "percentage_points"})


@dataclass(frozen=True)
class Figure:
    value: float | None = None
    """The number as written; ``scale`` says what it is counted in."""
    scale: ScaleWord | None = None
    percent: bool = False
    word: str | None = None  # "yes" or "no"
    text: str = ""  # Normalized answer, for text golds.
    either_sign: bool = False
    """The question asks how large a fall was, which people state with and without a minus."""


@dataclass(frozen=True)
class Gold:
    """A number (in ``scale`` units) or a short text; neither means it cannot be scored."""

    value: float | None = None
    scale: ScaleWord | None = None
    percent: bool = False
    text: str | None = None
    raw: float | None = None  # The dataset's own number, for the official comparisons.

    @property
    def scorable(self) -> bool:
        return self.value is not None or self.text is not None


def _yes_no(text: str) -> str | None:
    first = normalize_text(text).partition(" ")[0].strip(".")
    return first if first in {"yes", "no"} else None


def evidence_scale(text: str, title: str = "") -> ScaleWord | None:
    """The one scale a passage declares for its table cells; None if none or several."""
    words = {
        mention.inherited
        for mention in annotate(text, extract_numbers(text), title)
        if mention.cell and mention.basis == "stated" and mention.inherited
    }
    return words.pop() if len(words) == 1 else None


def _close(value: float, gold: float, *, exact: bool = False) -> bool:
    return value == gold if exact else math.isclose(value, gold, rel_tol=REL_TOL, abs_tol=1e-9)


def _only(mentions: list[NumberMention]) -> NumberMention | None:
    return mentions[0] if len(mentions) == 1 else None


def gold_from(
    answer: str,
    *,
    stated: str | None = None,
    unit: str = "",
    question: str = "",
    scale_in_evidence: ScaleWord | None = None,
) -> Gold:
    """Read a gold answer. ``stated`` is the source's own wording, ``unit`` an explicit unit.

    Without an explicit unit the scale comes from the wording, the question ("in millions")
    or the gold evidence, in that order; a number of a million or more is already in units.
    """
    answer = answer.strip()
    try:
        number: float | None = float(answer.replace(",", ""))
    except ValueError:
        mention = _only(extract_numbers(answer)) if len(answer) <= SHORT_ANSWER_CHARS else None
        number = None
        if mention is not None and not mention.year_like:
            number, stated = float(mention.value), stated or answer
    if number is None:
        word = _yes_no(answer)
        if word:
            return Gold(text=word)
        return Gold(text=answer) if answer and len(answer) <= SHORT_ANSWER_CHARS else Gold()
    if not math.isfinite(number):
        return Gold()
    if unit:
        found = _SCALE_WORD.search(unit)
        scale = found.group(1).lower() if found else None
        percent = "%" in unit or "percent" in unit.lower()
        return Gold(number, scale, percent, raw=number)  # type: ignore[arg-type]
    hint = _only(extract_numbers(stated)) if stated else None
    if hint is not None and hint.unit in _PERCENT_UNITS:
        written = float(hint.value)
        value = number * 100 if _close(written, number * 100) else number
        return Gold(value, percent=True, raw=number)
    if hint is not None and hint.scale_word:
        written = float(hint.value)
        scale_word: ScaleWord = hint.scale_word  # type: ignore[assignment]
        if _close(written * float(MULTIPLIERS[scale_word]), number):
            return Gold(written, scale_word, raw=number)
        if _close(written, number):
            return Gold(number, scale_word, raw=number)
    asked = _ASKED_SCALE.search(question)
    scale = asked.group(1).lower() if asked else scale_in_evidence
    if abs(number) >= 1_000_000:
        scale = None
    return Gold(number, scale, raw=number)  # type: ignore[arg-type]


# A question for the size of a fall: "24%" and "-24%" are both right answers to it.
_ASKS_FOR_FALL = re.compile(
    r"\b(?:decrease|decline|reduction|drop|fall|fell|loss|lower|shrink|shrank)[a-z]*\b", re.I
)


def _signed(value: float, segment: str, mention: NumberMention) -> float:
    """``decreased by 24%`` states -24%, exactly as the calculation behind it does."""
    return -value if value > 0 and polarity(segment, mention) < 0 else value


def read_text(answer: str, question: str) -> tuple[Figure, str]:
    """The figure of an answer's text, and where it was read: ``answer_line`` or ``text``."""
    line = parse_structured(answer).raw
    source = "text" if line is None else "answer_line"
    segment = MARKER.sub(" ", answer if line is None else line)
    mentions = extract_numbers(segment)
    candidates = [m for m in mentions if not m.year_like] or mentions
    distinct = {(m.value, m.scale_word, m.unit in _PERCENT_UNITS): m for m in candidates}
    if len(distinct) > 1:
        asked = {m.value for m in extract_numbers(question)}
        distinct = {key: m for key, m in distinct.items() if m.value not in asked}
    figure = Figure(word=_yes_no(segment), text=normalize_text(segment))
    if len(distinct) != 1:
        return figure, source
    mention = next(iter(distinct.values()))
    bps = mention.unit == "bps"
    return (
        Figure(
            _signed(float(mention.value) / (100 if bps else 1), segment, mention),
            mention.scale_word,  # type: ignore[arg-type]
            bps or mention.unit in _PERCENT_UNITS,
            figure.word,
            figure.text,
            bool(_ASKS_FOR_FALL.search(question)),
        ),
        source,
    )


def read_calculation(calculation: Calculation, question: str) -> Figure:
    """The structured result: base units, shown in the unit's scale."""
    return replace(_result(calculation), either_sign=bool(_ASKS_FOR_FALL.search(question)))


def _result(calculation: Calculation) -> Figure:
    result = calculation.result.strip()
    unit = calculation.unit
    word = {"yes": "yes", "true": "yes", "no": "no", "false": "no"}.get(result.lower())
    if unit is not None and unit.display == "boolean" and result in {"0", "1"}:
        word = "yes" if result == "1" else "no"
    if word:
        return Figure(word=word, text=word)
    value = float(result)
    text = normalize_text(result)
    if unit is None:
        return Figure(value, text=text)
    if unit.kind == "percent":
        return Figure(value, percent=True, text=text)
    if unit.kind == "ratio" and unit.display == "percent":
        return Figure(value * 100, percent=True, text=text)
    if unit.scale:
        return Figure(value / float(MULTIPLIERS[unit.scale]), unit.scale, text=text)
    return Figure(value, text=text)


def tolerant(figure: Figure, gold: Gold) -> bool:
    if gold.text is not None:
        if gold.text in {"yes", "no"}:
            return figure.word == gold.text
        return f" {normalize_text(gold.text)} " in f" {figure.text} "
    value, target = figure.value, gold.value
    if value is None or target is None:
        return False
    written = float(MULTIPLIERS[figure.scale]) if figure.scale else None
    stated = float(MULTIPLIERS[gold.scale]) if gold.scale else None
    readings = [(value, target)]
    if gold.percent or figure.percent:
        if gold.percent and not figure.percent:
            readings.append((value * 100, target))
        if figure.percent and not gold.percent and not gold.scale:
            readings.append((value / 100, target))
    elif written and stated:
        readings = [(value * written, target * stated)]
    elif stated:
        readings.append((value, target * stated))
    elif written:
        readings.append((value * written, target))
    if figure.either_sign:
        readings += [(-first, second) for first, second in readings]
    plain = not (gold.scale or gold.percent or figure.scale or figure.percent)
    year = plain and target.is_integer() and 1900 <= target <= 2100
    return any(_close(first, second, exact=year) for first, second in readings)


def number_match(value: float | None, gold: float) -> bool:
    """T2-RAGBench "Number Match" with its epsilon of 0.01 (Strich et al., EACL 2026)."""
    if value is None or not math.isfinite(value):
        return False
    found, target = abs(value), abs(gold)
    if found < REL_TOL and target < REL_TOL:
        return True
    if not found or not target:
        return False
    ratio = found / target
    return abs(ratio * 10.0 ** -round(math.log10(ratio)) - 1) < REL_TOL


def scores(figure: Figure | None, gold: Gold) -> dict[str, float | None]:
    """Every metric for one answer; ``None`` for a gold that cannot be scored."""
    if not gold.scorable:
        return dict.fromkeys(METRICS)
    if figure is None:
        return dict.fromkeys(METRICS, 0.0)
    correct = tolerant(figure, gold)
    if gold.raw is None:
        return dict.fromkeys(METRICS, float(correct))
    value = None
    if figure.value is not None:
        value = round(figure.value / 100 if figure.percent else figure.value, 5)
    target = round(gold.raw, 5)
    return {
        "tolerant": float(correct),
        "official": float(official.official_correct(value, target)),
        "pot": float(official.tolerant_correct(value, target)),
        "lenient": float(official.lenient_correct(value, target)),
        "number_match": float(number_match(figure.value, gold.raw)),
    }


def perfect(gold: Gold) -> str | None:
    """A correct answer as a person writes it: four significant figures and the unit."""
    if gold.value is None:
        return gold.text
    number = gold.value
    written = str(int(number)) if number.is_integer() else format(Decimal(f"{number:.4g}"), "f")
    return written + ("%" if gold.percent else "") + (f" {gold.scale}" if gold.scale else "")
