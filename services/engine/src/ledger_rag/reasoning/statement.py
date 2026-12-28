"""One answer sentence for a bound program, written from the evidence and the result.

The wording is fixed and every number comes from ``generation.program``, so a small model
cannot drop a scale, mistype a digit or turn a loss into a profit while it writes. Names and
periods are those of the evidence; where they are not certain the sentence does without them.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

from ledger_rag.core.models import CalculationStep
from ledger_rag.generation.program import SCALE_NOT_STATED, state_as
from ledger_rag.planning.analysis import METRICS
from ledger_rag.reasoning.binding import Asked, Bound, Constant, Op, Tree, leaves
from ledger_rag.reasoning.figures import PERCENT_UNITS, Figure, when

MAX_LISTED = 4
MAX_QUOTED_CHARS = 240
# Words that start a row label only because it is a label; a company name keeps its capital.
_COMMON = frozenset(
    word for forms in METRICS.values() for form in forms for word in form.split()
) | {"basic", "diluted", "cost", "costs", "income", "loss", "other", "provision", "average"}
_LOSS_NOTE = re.compile(r"\s*\((?:loss(?:es)?|deficit)\)", re.I)
_PROFIT = re.compile(r"\b(?:income|profits?|earnings)\b(?! tax)", re.I)
# Rows that filings print in parentheses although their amounts are not called negative.
_OUTLAY = re.compile(
    r"\b(?:loss(?:es)?|costs?|expenses?|charges?|tax(?:es)?|depreciation|amortization|dividends?|"
    r"repurchases?|expenditures?|payments?|purchases?|provision|deficit|outflows?|used)\b",
    re.I,
)
_MARKUP = re.compile(r"[\[\]<>|`*#]|://|\bwww\.")
_SINGULAR = re.compile(r"(?:[^s]|ss|sis|EPS)$")


@dataclass(frozen=True)
class _Shown:
    """How a figure is worded; ``unsigned`` means its name carries the minus ("net loss")."""

    name: str
    value: str
    period: str = ""
    owner: str = ""
    """Whose figure it is, only when an answer uses figures of several companies."""
    unsigned: bool = False

    @property
    def at(self) -> str:
        """Value, period and owner: "USD 120 million in 2024"."""
        return f"{self.value}{when(self.period)}{f' ({self.owner})' if self.owner else ''}"

    @property
    def phrase(self) -> str:
        """The figure inside a sentence: "net sales of USD 120 million in 2024"."""
        first, _, rest = self.name.partition(" ")
        name = f"{first.lower()} {rest}".rstrip() if first.lower() in _COMMON else self.name
        return f"{name} of {self.at}" if name else self.at

    def same(self, other: "_Shown") -> bool:
        return (self.name, self.owner) == (other.name, other.owner)


def _shown(leaf: Figure | Asked, *, signed: bool = False) -> _Shown:
    if isinstance(leaf, Asked):
        return _Shown("", leaf.mention.text)
    label, negative = leaf.label, leaf.amount < 0
    if signed:
        return _Shown(label, leaf.state(), leaf.period)
    if not negative:
        return _Shown(_LOSS_NOTE.sub("", label), leaf.state(), leaf.period)
    plain = _LOSS_NOTE.sub("", label)
    if _PROFIT.search(plain):
        plain = _PROFIT.sub(lambda m: "Loss" if m[0][0].isupper() else "loss", plain, count=1)
    elif not _OUTLAY.search(plain) or "(" in plain:
        return _Shown(label, leaf.state(), leaf.period)
    return _Shown(plain, leaf.state(signed=False), leaf.period, unsigned=True)


def _figures(tree: Tree) -> list[Figure]:
    return [leaf for leaf in leaves(tree) if isinstance(leaf, Figure)]


def _listed(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


class _Writer:
    def __init__(self, bound: Bound, step: CalculationStep) -> None:
        self.step = step
        self.unknown = bound.run is not None and step.index in bound.run.unknown_scale
        self.value = Decimal(step.result)
        self.tree = bound.tree
        if isinstance(self.tree, Op) and self.tree.args[-1] == Constant(Decimal(100)):
            self.tree = self.tree.args[0]
        self.several = len({figure.owner for figure in _figures(self.tree)}) > 1

    def shown(self, leaf: Figure | Asked, *, signed: bool = False) -> _Shown:
        shown = _shown(leaf, signed=signed)
        if self.several and isinstance(leaf, Figure):
            return replace(shown, owner=leaf.owner)
        return shown

    def result(self, *, signed: bool = True) -> str:
        step = self.step
        if not signed:
            step = step.model_copy(update={"result": step.result.lstrip("-")})
        return state_as(step, self.unknown) or ""

    def write(self) -> str:
        tree = self.tree
        asked = [leaf for leaf in leaves(tree) if isinstance(leaf, Asked)]
        if isinstance(tree, Op):
            if tree.op == "greater":
                return self._comparison(*tree.args)
            if not asked and all(isinstance(arg, Figure) for arg in tree.args):
                figures = [arg for arg in tree.args if isinstance(arg, Figure)]
                if tree.op == "percent_change":
                    return self._change(*figures)
                if tree.op == "subtract":
                    return self._difference(*figures)
                if tree.op == "divide":
                    return self._quotient(*figures)
                if tree.op in {"add", "table_sum", "table_average", "table_max", "table_min"}:
                    return self._aggregate(tree.op, figures)
        return self._general(asked)

    def _general(self, asked: Sequence[Asked]) -> str:
        """Any other program: the result and the figures it was calculated from."""
        inputs = self._inputs()
        source = f", calculated from {_listed(inputs)}" if len(inputs) <= MAX_LISTED else ""
        if asked:
            assumed = dict.fromkeys(f"the assumption of {leaf.mention.text}" for leaf in asked)
            return f"On {_listed(list(assumed))}, the result would be {self.result()}{source}"
        return f"The result is {self.result()}{source}"

    def _inputs(self) -> list[str]:
        return list(dict.fromkeys(self.shown(figure).phrase for figure in _figures(self.tree)))

    def _comparison(self, left: Tree, right: Tree) -> str:
        answer = "Yes" if self.value else "No"
        if not (isinstance(left, Figure | Asked) and isinstance(right, Figure | Asked)):
            return self._compared_results(answer)
        relation = "above" if left.amount > right.amount else "below"
        if left.amount == right.amount:
            relation = "equal to"
        if isinstance(left, Asked):  # The evidence comes first, the user's figure second.
            left, right = right, left
            relation = {"above": "below", "below": "above"}.get(relation, relation)
        if isinstance(left, Asked):
            return self._compared_results(answer)
        signed = left.amount < 0 or right.amount < 0
        first, second = self.shown(left, signed=signed), self.shown(right, signed=signed)
        if first.name:
            other = second.at if second.name == first.name else second.phrase
            return f"{answer}: {first.name} {_verb(first.name)} {first.at}, {relation} {other}"
        return f"{answer}: {first.phrase} is {relation} {second.phrase}"

    def _compared_results(self, answer: str) -> str:
        inputs = self._inputs()
        named = _listed(inputs) if len(inputs) <= MAX_LISTED else "the cited figures"
        return f"{answer}, based on {named}"

    def _pair(self, old: Figure, new: Figure) -> tuple[_Shown, _Shown, bool]:
        """Both figures under one name, and whether the size of the later one is larger."""
        signed = (old.amount < 0) != (new.amount < 0)
        first, second = self.shown(old, signed=signed), self.shown(new, signed=signed)
        grown = abs(new.amount) > abs(old.amount) if second.unsigned else new.amount > old.amount
        return first, second, grown

    def _change(self, old: Figure, new: Figure) -> str:
        first, second, grown = self._pair(old, new)
        percent = self.result(signed=False)
        if not self.value and first.same(second):
            return f"{first.name or 'The figure'} was unchanged at {second.at}"
        if not first.same(second):
            relation = f"{percent} {'above' if grown else 'below'}" if self.value else "equal to"
            return f"{second.phrase} was {relation} {first.phrase}"
        moved = f"from {first.at} to {second.at}"
        if first.name:
            return f"{first.name} {'increased' if grown else 'decreased'} by {percent}, {moved}"
        return f"The {'increase' if grown else 'decrease'} {moved} is {percent}"

    def _difference(self, left: Figure, right: Figure) -> str:
        first, second, grown = self._pair(right, left)
        points = {left.mention.unit, right.mention.unit} & PERCENT_UNITS
        size = self.result(signed=False)
        if points:
            size = size.replace("%", " percentage points")
        moved = left.years and right.years and left.period != right.period
        if first.same(second) and first.name and moved:
            if not self.value:
                return f"{first.name} was unchanged at {second.at}"
            verb = "increased" if grown else "decreased"
            return f"{first.name} {verb} by {size}, from {first.at} to {second.at}"
        return f"The difference between {second.phrase} and {first.phrase} is {size}"

    def _quotient(self, left: Figure, right: Figure) -> str:
        first, second = self.shown(left), self.shown(right)
        signed = (self.value < 0) != (first.unsigned != second.unsigned)
        value = f"-{self.result(signed=False)}" if signed else self.result(signed=False)
        if first.period == second.period:
            first = replace(first, period="")
        if self.step.kind == "percent" or value.endswith("%"):
            return f"{first.phrase} was {value} of {second.phrase}"
        if self.step.kind == "ratio":
            return f"The ratio of {first.phrase} to {second.phrase} was {value}"
        return f"{first.phrase} divided by {second.phrase} is {value}"

    def _aggregate(self, op: str, figures: Sequence[Figure]) -> str:
        if all(figure.years for figure in figures):
            figures = sorted(figures, key=lambda figure: max(figure.years))
        mixed = len({figure.amount < 0 for figure in figures}) > 1
        shown = [self.shown(figure, signed=mixed) for figure in figures]
        unsigned = all(item.unsigned for item in shown)
        value = self.result(signed=not unsigned)
        if op == "add" and len(figures) == 2 and mixed:
            first, second = (self.shown(figure) for figure in figures)
            if second.unsigned and not first.unsigned:  # sales of 5,000 less cost of (3,000)
                return f"{first.phrase} minus {second.phrase} is {self.result()}"
        names, periods = {item.name for item in shown}, [item.period for item in shown]
        name = names.pop() if len(names) == 1 and not self.several else ""
        if op in {"table_max", "table_min"}:
            word = "highest" if (op == "table_max") != unsigned else "lowest"
            peak = (max if op == "table_max" else min)(
                range(len(figures)), key=lambda index: figures[index].amount
            )
            others = [item.at if name else item.phrase for item in shown]
            best = others.pop(peak)
            rest = f", compared with {_listed(others)}" if 0 < len(others) < MAX_LISTED else ""
            subject = f"{name} {_verb(name)} {word} at" if name else f"The {word} is"
            return f"{subject} {best}{rest}"
        if name and all(periods) and len(set(periods)) == len(periods):
            over = f"{periods[0]} to {periods[-1]}"
            if len(shown) <= MAX_LISTED:
                over = f"{_listed(periods)} ({_listed([item.value for item in shown])})"
            verb = "averaged" if op == "table_average" else "totaled"
            return f"{name} {verb} {value} over {over}"
        noun = "average" if op == "table_average" else "total"
        listed = f" of {_listed([item.phrase for item in shown])}"
        return f"The {noun}{listed if len(shown) <= MAX_LISTED else ''} is {value}"


def _verb(name: str) -> str:
    return "was" if _SINGULAR.search(name) else "were"


def _stated(figure: Figure) -> str:
    """A figure the evidence states as it is; a short sentence of prose says it best."""
    sentence = " ".join(figure.sentence.split()).rstrip(". ")
    if sentence and len(sentence) <= MAX_QUOTED_CHARS and not _MARKUP.search(sentence):
        return sentence
    shown = _shown(figure)
    if shown.name:
        return f"{shown.name} {_verb(shown.name)} {shown.at}"
    return f"The evidence states {shown.at}"


def compose(bound: Bound) -> str:
    """The answer with its citation markers."""
    if isinstance(bound.tree, Figure):
        text = _stated(bound.tree)
        cited = [bound.tree.citation.id]
    else:
        step = bound.result
        if bound.run is None or step is None:
            raise ValueError("A calculated answer needs its calculation")
        text = _Writer(bound, step).write()
        cited = bound.run.calculation.citation_ids
    if SCALE_NOT_STATED in text:  # Once is enough when several figures lack a scale.
        text = text.replace(SCALE_NOT_STATED, "") + SCALE_NOT_STATED
    companies = {figure.company for figure in _figures(bound.tree)}
    company = companies.pop() if len(companies) == 1 else ""
    # A digit in a name ("3M") would be read as a figure without evidence.
    if company.lower() not in text.lower() and not re.search(r"\d", company):
        text += f" ({company})"
    markers = "".join(f"[{identifier}]" for identifier in cited)
    return f"{text[0].upper()}{text[1:]} {markers}."
