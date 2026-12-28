"""Run a reader's program on the evidence-bound calculator.

A reader writes numbers as the page prints them, ``(120 - 100) / 100 * 100``. The calculator
(``generation.program``) takes positions in cited passages, keeps amounts in base units and
percentages as fractions, and derives the unit of the result. Binding translates one into the
other: every literal becomes the evidence number it was copied from, and the reader's own unit
conversions (``* 100``, ``/ 1000``) are dropped, because the evidence already carries them.

A literal that is not in the evidence or the question, or that could be two different figures,
makes the program invalid. Nothing is guessed.
"""

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from difflib import get_close_matches
from typing import Any, Literal

from ledger_rag.core.models import CalculationStep
from ledger_rag.generation.evidence import NO_ANSWER
from ledger_rag.generation.program import (
    CONSTANTS,
    EvidenceSpan,
    NumberMention,
    ProgramError,
    ProgramRun,
    execute_program,
    extract_numbers,
)
from ledger_rag.generation.scale import annotate
from ledger_rag.planning.analysis import find_years
from ledger_rag.reasoning.consistency import Candidate
from ledger_rag.reasoning.dsl import TABLE_OPS, Program, ProgramParseError
from ledger_rag.reasoning.expression import read_program
from ledger_rag.reasoning.figures import PERCENT_UNITS, Figure, Passage
from ledger_rag.reasoning.grounding import CONSTANTS as COUNTS
from ledger_rag.reasoning.grounding import Evidence
from ledger_rag.reasoning.solver import Problem

Reason = Literal["parse", "unbound", "ambiguous", "units", "sign", "period", "execution"]
DECLINED = "declined"
_HUNDREDS = {Decimal(100): 1, Decimal(10_000): 2}
_CONVERSIONS = frozenset(Decimal(10) ** power for power in (3, 6, 9))
_AGGREGATE_COLUMN = re.compile(r"\b(?:total|change|increase|decrease|variance)\b|%", re.I)
_PERCENT_WANTED = re.compile(
    r"%|\b(?:percent(?:age)?|margins?|portion|proportion|fraction|share of|rate)\b", re.I
)


class BindingError(ValueError):
    """A program that cannot be bound; ``reason`` is a closed code and holds no text."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


@dataclass(frozen=True)
class Asked:
    """A number the user supplied: an assumption or a threshold, never evidence."""

    mention: NumberMention

    @property
    def amount(self) -> Decimal:
        return self.mention.operand_value

    @property
    def ratio(self) -> bool:
        return self.mention.unit in PERCENT_UNITS


@dataclass(frozen=True)
class Constant:
    value: Decimal


@dataclass(frozen=True)
class Op:
    op: str
    args: tuple["Tree", ...]


Tree = Figure | Asked | Constant | Op


@dataclass(frozen=True)
class Bound:
    """A program that ran on the evidence. Samples with the same ``key`` agree."""

    tree: Tree
    key: str
    run: ProgramRun | None = None
    """None for a single figure, which needs no calculation."""

    @property
    def result(self) -> CalculationStep | None:
        return self.run.calculation.steps[-1] if self.run else None


@dataclass(frozen=True)
class _Reading:
    """A bound value and how the reader's number for it differs.

    reader's number = ``sign`` * 100 ** ``hundreds`` * bound value, for amounts up to the scale
    of the evidence. "5.2" read from "5.2%" has one hundred, "1,234" read from "(1,234)" has a
    negative sign.
    """

    tree: Tree
    sign: int = 1
    hundreds: int = 0
    ratio: bool = False


def leaves(tree: Tree) -> Iterator[Figure | Asked]:
    if isinstance(tree, Op):
        for arg in tree.args:
            yield from leaves(arg)
    elif not isinstance(tree, Constant):
        yield tree


def _terms(tree: Tree) -> tuple[Tree, ...]:
    """What a sum adds up; the tree itself when it is no sum."""
    return tree.args if isinstance(tree, Op) and tree.op in {"add", "table_sum"} else (tree,)


def _in_money(tree: Tree) -> bool:
    """Whether a value is an amount in thousands, millions or billions; share counts are not."""
    return any(
        not leaf.ratio
        and leaf.mention.row_kind != "shares"
        and leaf.mention.absolute != leaf.mention.value
        for leaf in leaves(tree)
    )


def _digits(value: Decimal) -> str:
    return f"{value:.6g}"


def _constant(literal: str) -> Decimal | None:
    """The count or unit factor a literal may stand for."""
    if literal.startswith("const_"):
        name = literal.removeprefix("const_")
        return Decimal(-1) if name == "m1" else Decimal(name)
    if not re.fullmatch(r"\d+", literal):
        return None
    value = Decimal(literal)
    return value if value in COUNTS else None


def _hundreds(literal: str, mention: NumberMention) -> int | None:
    """Powers of 100 between a literal and the bound value; None if it is another number."""
    written = abs(Decimal(literal.rstrip("%")))
    if mention.unit in PERCENT_UNITS:
        if written == abs(mention.value):
            points = 2 if mention.unit == "bps" else 1
            return 0 if literal.endswith("%") else points
        fraction = not literal.endswith("%") and written == abs(mention.operand_value)
        return 0 if fraction else None
    if literal.endswith("%"):
        return None
    return 0 if written in {abs(mention.value), abs(mention.absolute)} else None


def _fold(label: str) -> str:
    return " ".join(re.findall(r"[a-z0-9%&$]+", re.sub(r"\(\d+\)", "", label.lower())))


def _earlier(left: Figure, right: Figure) -> bool:
    """Whether ``left`` is of an earlier year; False when a period is not known."""
    return bool(left.years and right.years) and max(left.years) < max(right.years)


def _one_meaning(matches: Sequence[tuple[Figure, int]]) -> bool:
    """Whether equal digits also mean the same amount in the same unit and currency."""
    currencies = {f.mention.currency or f.mention.table_currency for f, _ in matches}
    return (
        len({(f.amount, f.ratio, f.scale_known) for f, _ in matches}) == 1
        and len({"USD" if code == "$" else code for code in currencies} - {None}) <= 1
    )


class Binder:
    """Binds programs over the passages one reader saw."""

    def __init__(self, passages: Sequence[Passage], question: str) -> None:
        self._passages = passages
        self._question = question
        self._years = find_years(question)
        self._asked = [
            Asked(mention)
            for mention in annotate(question, extract_numbers(question, include_years=False))
        ]

    def bind(self, reply: str) -> Bound:
        """The program of a reply, executed; raises :class:`BindingError`."""
        try:
            program = read_program(reply)
        except ProgramParseError:
            raise BindingError("parse") from None
        literals = self._literals(program)
        if program.value is not None:
            return self._run(self._operand(program.value, (), literals))
        results: list[_Reading] = []
        for step in program.steps:
            if step.op in TABLE_OPS:
                results.append(self._row(step.op, step.args[0]))
            else:
                results.append(self._step(step.op, *step.args, results, literals))
        return self._run(results[-1])

    # --- literals -------------------------------------------------------------------

    def _literals(self, program: Program) -> dict[str, _Reading]:
        """Each literal of the program as the one figure it was copied from.

        Literals a constant could explain are left out if they match nothing; ``_step`` decides.
        """
        written = [program.value] if program.value is not None else []
        compared: set[str] = set()
        for step in program.steps:
            if step.op not in TABLE_OPS:
                written += [arg for arg in step.args if not arg.startswith(("#", "const_"))]
                if step.op == "greater":
                    compared |= set(step.args)
        found: dict[str, list[tuple[Figure, int]]] = {}
        bound: dict[str, _Reading] = {}
        for literal in dict.fromkeys(written):
            asked = self._question_number(literal)
            matches = [
                (figure, hundreds)
                for passage in self._passages
                for figure in passage.figures
                if (hundreds := _hundreds(literal, figure.mention)) is not None
            ]
            if asked and isinstance(asked.tree, Asked):
                amount, ratio = abs(asked.tree.amount), asked.tree.ratio
                same = [m for m in matches if (abs(m[0].amount), m[0].ratio) == (amount, ratio)]
                if literal in compared or not same:
                    bound[literal] = asked
                    continue
                matches = same
            if matches:
                found[literal] = matches
            elif _constant(literal) is None:
                raise BindingError("unbound")
        for literal, figure, hundreds in self._choose(found):
            sign = -1 if literal.startswith("-") != (figure.mention.value < 0) else 1
            bound[literal] = _Reading(figure, sign, hundreds, figure.ratio)
        return bound

    def _question_number(self, literal: str) -> _Reading | None:
        matches = {
            (asked.amount, asked.ratio): (asked, hundreds)
            for asked in self._asked
            if (hundreds := _hundreds(literal, asked.mention)) is not None
        }
        if len(matches) != 1:
            return None
        asked, hundreds = next(iter(matches.values()))
        sign = -1 if literal.startswith("-") != (asked.mention.value < 0) else 1
        return _Reading(asked, sign, hundreds, asked.ratio)

    def _choose(
        self, found: Mapping[str, list[tuple[Figure, int]]]
    ) -> Iterator[tuple[str, Figure, int]]:
        """One figure per literal, from the passages that hold all of them if there are any."""
        certain = [matches for literal, matches in found.items() if _constant(literal) is None]
        homes = [
            passage.citation.id
            for passage in self._passages
            if all(any(f.citation.id == passage.citation.id for f, _ in m) for m in certain)
        ]
        agreed: dict[str, list[tuple[Figure, int]]] = {}
        for literal, matches in found.items():
            near = [m for m in matches if m[0].citation.id in homes] or matches
            labels = {f.label for f, _ in near if f.scale_known}
            # The same row without its caption, for example in a neighbouring passage.
            agreed[literal] = [
                m for m in near if m[0].scale_known or m[0].label not in labels - {""}
            ]
        # A number of several meanings is the one in the row of a number that has only one.
        rows = {
            (f.citation.id, f.place)
            for literal, matches in agreed.items()
            if _constant(literal) is None and _one_meaning(matches)
            for f, _ in matches
        }
        ambiguous: set[str] = set()
        for literal, matches in agreed.items():
            if not _one_meaning(matches):
                agreed[literal] = [m for m in matches if (m[0].citation.id, m[0].place) in rows]
                if not agreed[literal] or not _one_meaning(agreed[literal]):
                    ambiguous.add(literal)
        if any(_constant(literal) is None for literal in ambiguous):
            raise BindingError("ambiguous")
        support = Counter(
            place
            for literal, matches in agreed.items()
            if _constant(literal) is None
            for place in {(f.citation.id, f.place) for f, _ in matches}
        )
        for literal in found:
            if literal in ambiguous:
                continue  # only usable as a constant
            most = max(support[f.citation.id, f.place] for f, _ in agreed[literal])
            best = [m for m in agreed[literal] if support[m[0].citation.id, m[0].place] == most]
            figure, hundreds = best[0]
            # Equal numbers of different rows or periods: right value, unknown name.
            if len({f.label for f, _ in best}) > 1:
                figure = replace(figure, label="", period="")
            elif len({f.period for f, _ in best}) > 1:
                asked = [m for m in best if m[0].years & set(self._years)]
                if len({f.period for f, _ in asked}) == 1:
                    figure, hundreds = asked[0]
                else:
                    figure = replace(figure, period="")
            yield literal, figure, hundreds

    def _operand(
        self, arg: str, results: Sequence[_Reading], literals: Mapping[str, _Reading]
    ) -> _Reading:
        if arg.startswith("#"):
            return results[int(arg[1:])]
        if arg not in literals:
            raise BindingError("unbound")
        return literals[arg]

    # --- steps ----------------------------------------------------------------------

    def _row(self, op: str, name: str) -> _Reading:
        """An aggregate over one table row; rows of two tables never merge."""
        rows = [row for passage in self._passages for row in passage.rows]
        labels = {_fold(row.label) for row in rows}
        wanted = _fold(name)
        if wanted not in labels:
            wanted = next(iter(get_close_matches(wanted, sorted(labels), n=1, cutoff=0.85)), "")
        matches = [row for row in rows if wanted and _fold(row.label) == wanted]
        if not matches:
            raise BindingError("unbound")
        readings = {
            tuple((f.amount, f.ratio, f.scale_known, f.period) for f in row.figures)
            for row in matches
        }
        figures = matches[0].figures
        periods = [figure.period for figure in figures]
        mixed = any(periods) and (not all(periods) or len(set(periods)) < len(periods))
        if len(readings) > 1 or mixed or any(_AGGREGATE_COLUMN.search(f.column) for f in figures):
            raise BindingError("ambiguous")
        return _Reading(Op(op, figures), ratio=figures[0].ratio)

    def _step(
        self,
        op: str,
        left: str,
        right: str,
        results: Sequence[_Reading],
        literals: Mapping[str, _Reading],
    ) -> _Reading:
        sides = [(left, right, False)] if op != "greater" else []
        if op in {"add", "subtract", "multiply"}:
            sides.append((right, left, True))
        for arg, literal, first in sides:
            factor = None if literal.startswith("#") else _constant(literal)
            if factor is None or (arg not in literals and not arg.startswith("#")):
                continue
            reading = self._operand(arg, results, literals)
            scaled = self._with_constant(reading, op, factor, literal in literals, first)
            if scaled is not None:
                return scaled
        x, y = (self._operand(arg, results, literals) for arg in (left, right))
        if op == "exp":
            raise BindingError("unbound")
        if op == "multiply":
            if _in_money(x.tree) and _in_money(y.tree):
                raise BindingError("units")  # millions times millions
            return _Reading(
                _assumed_growth(x.tree, y.tree) or Op(op, (x.tree, y.tree)),
                x.sign * y.sign,
                x.hundreds + y.hundreds,
                x.ratio and y.ratio,
            )
        if op == "divide":
            if x.ratio and not y.ratio:
                raise BindingError("units")
            return _Reading(
                Op(op, (x.tree, y.tree)),
                x.sign * y.sign,
                x.hundreds - y.hundreds,
                x.ratio == y.ratio,
            )
        if (x.ratio, x.hundreds) != (y.ratio, y.hundreds):
            raise BindingError("units")
        if op == "greater":
            if x.sign != y.sign:
                raise BindingError("sign")
            pair = (x.tree, y.tree) if x.sign > 0 else (y.tree, x.tree)
            return _Reading(Op(op, pair))
        if x.sign != y.sign:
            # "500 - 1,234" for a loss printed as (1,234) dropped the sign. Between different
            # rows the parentheses are layout: "sales - cost" with cost printed as (3,000).
            if op == "subtract" and _same_measure(x.tree, y.tree):
                raise BindingError("sign")
            op = "add" if op == "subtract" else "subtract"
        terms = (*_terms(x.tree), *_terms(y.tree)) if op == "add" else ()
        tree = Op("table_sum", terms) if len(terms) > 2 else Op(op, (x.tree, y.tree))
        return replace(x, tree=tree)

    def _with_constant(
        self, reading: _Reading, op: str, factor: Decimal, stated: bool, first: bool
    ) -> _Reading | None:
        """``reading`` combined with a count or unit factor; None where it cannot be one."""
        tree, constant = reading.tree, Constant(factor)
        if op in {"add", "subtract"}:  # 1 + growth, "138.2 - 100" of an index in percent
            whole = Decimal(100) ** reading.hundreds
            if not reading.ratio or reading.sign < 0 or factor != whole:
                return None
            pair = (Constant(Decimal(1)), tree) if first else (tree, Constant(Decimal(1)))
            return replace(reading, tree=Op(op, pair))
        if op == "exp":
            usable = reading.ratio and not reading.hundreds and factor in CONSTANTS
            return replace(reading, tree=Op(op, (tree, constant))) if usable else None
        if factor == 1:
            return reading
        if factor == -1:
            return replace(reading, sign=-reading.sign)
        if factor in _HUNDREDS:
            step = _HUNDREDS[factor] if op == "multiply" else -_HUNDREDS[factor]
            hundreds = reading.hundreds + step
            # Between amounts "/ 100" is a division by a figure if the evidence has that figure.
            if not stated or reading.ratio or reading.hundreds:
                return replace(reading, hundreds=hundreds)
            return None
        if factor in _CONVERSIONS:
            known = all(isinstance(f, Asked) or f.scale_known for f in leaves(tree))
            scaled = any(f.mention.absolute != f.mention.value for f in leaves(tree))
            if reading.ratio or not known or not scaled:
                return None
            if stated:
                raise BindingError("ambiguous")  # a conversion or the evidence's own 1,000
            return reading
        terms = _terms(tree)
        if op == "divide" and len(terms) == factor:
            return replace(reading, tree=Op("table_average", terms))
        if stated:
            return None
        return replace(reading, tree=Op(op, (tree, constant))) if factor in CONSTANTS else None

    # --- result ---------------------------------------------------------------------

    def _run(self, reading: _Reading) -> Bound:
        reading = self._ordered(reading)
        tree = reading.tree
        self._check_periods([leaf for leaf in leaves(tree) if isinstance(leaf, Figure)])
        if isinstance(tree, Figure):  # stated as it is, or only converted to another unit
            if reading.hundreds and not tree.ratio:
                raise BindingError("units")
            return Bound(tree, f"{'ratio' if tree.ratio else 'amount'}:{_digits(tree.amount)}")
        if not isinstance(tree, Op):
            raise BindingError("unbound")
        citations = [passage.citation for passage in self._passages]
        run = self._execute(tree, citations)
        last = run.calculation.steps[-1]
        if last.kind == "boolean":
            return Bound(tree, "yes" if last.result == "1" else "no", run)
        if last.kind in {"ratio", "percent"}:
            if reading.hundreds not in {0, 1}:
                raise BindingError("units")
            shown = last.unit is not None and last.unit.display == "percent"
            if not shown and (reading.hundreds or _PERCENT_WANTED.search(self._question)):
                tree = Op("multiply", (tree, Constant(Decimal(100))))
                run = self._execute(tree, citations)
                last = run.calculation.steps[-1]
        elif reading.hundreds:
            raise BindingError("units")
        value = Decimal(last.result) / (100 if last.kind == "percent" else 1)
        if isinstance(tree, Op) and tree.op == "subtract":
            value = abs(value)  # The order of a difference is wording, not another answer.
        elif reading.sign < 0 and not _wording_carries_sign(tree):
            raise BindingError("sign")
        kind = "ratio" if last.kind in {"ratio", "percent"} else "amount"
        return Bound(tree, f"{kind}:{_digits(value)}", run)

    def _execute(self, tree: Tree, citations: Sequence[Any]) -> ProgramRun:
        steps: list[dict[str, Any]] = []

        def argument(node: Tree) -> Any:
            if isinstance(node, Figure):
                return EvidenceSpan(node.citation.id, node.mention.core_start)
            if isinstance(node, Asked):
                return {"question_quote": node.mention.text}
            if isinstance(node, Constant):
                return {"constant": str(node.value)}
            args = [argument(arg) for arg in node.args]
            steps.append({"op": node.op, "args": args})
            return {"ref": f"#{len(steps) - 1}"}

        argument(tree)
        try:
            return execute_program({"steps": steps}, citations, self._question)
        except ProgramError:
            raise BindingError("execution") from None

    def _ordered(self, reading: _Reading) -> _Reading:
        """Growth as ``percent_change(old, new)`` and a difference as later minus earlier."""
        tree = reading.tree
        if not isinstance(tree, Op):
            return reading
        if tree.op == "subtract" and _same_measure(*tree.args):
            left, right = tree.args
            if isinstance(left, Figure) and isinstance(right, Figure) and _earlier(left, right):
                return replace(reading, tree=Op("subtract", (right, left)), sign=-reading.sign)
            return reading
        change = _change(tree)
        if change is None:
            return reading
        old, new = change
        if isinstance(old, Figure) and isinstance(new, Figure):
            if _earlier(new, old) and _same_measure(old, new):
                raise BindingError("period")  # growth over the later period
            if (old.amount < 0) != (new.amount < 0):
                raise BindingError("sign")  # growth across zero is undefined
        return replace(reading, tree=Op("percent_change", (old, new)), sign=1)

    def _check_periods(self, figures: Sequence[Figure]) -> None:
        """Figures of other years than the question names do not answer it."""
        if not self._years or not figures or not all(figure.years for figure in figures):
            return
        if not any(set(self._years) & figure.years for figure in figures):
            raise BindingError("period")
        if len(self._years) > 1:
            span = set(range(min(self._years), max(self._years) + 1))
            if not all(span & figure.years for figure in figures):
                raise BindingError("period")


def _same_measure(left: Tree, right: Tree) -> bool:
    return (
        isinstance(left, Figure)
        and isinstance(right, Figure)
        and bool(left.label)
        and _fold(left.label) == _fold(right.label)
        and left.owner == right.owner
    )


def _change(tree: Op) -> tuple[Tree, Tree] | None:
    """(old, new) of ``(new - old) / old``, ``new / old - 1`` or a decline ``(old - new) / old``."""
    if tree.op == "subtract":
        ratio, one = tree.args
        if one == Constant(Decimal(1)) and isinstance(ratio, Op) and ratio.op == "divide":
            return ratio.args[1], ratio.args[0]
        return None
    if tree.op != "divide":
        return None
    difference, base = tree.args
    if not isinstance(difference, Op) or difference.op != "subtract":
        return None
    left, right = difference.args
    if base == right:
        return right, left
    if base == left and isinstance(left, Figure) and isinstance(right, Figure):
        if _same_measure(left, right) and _earlier(left, right):
            return left, right
    return None


def _assumed_growth(left: Tree, right: Tree) -> Tree | None:
    """``120 * (1 + 10%)`` as ``120 + 120 * 10%``: an assumption alone is no evidence."""
    for base, factor in ((left, right), (right, left)):
        if isinstance(factor, Op) and factor.op in {"add", "subtract"}:
            one, rate = (
                factor.args
                if factor.op == "subtract"
                else sorted(factor.args, key=lambda arg: not isinstance(arg, Constant))
            )
            if one == Constant(Decimal(1)) and isinstance(rate, Asked):
                return Op(factor.op, (base, Op("multiply", (base, rate))))
    return None


def _wording_carries_sign(tree: Tree) -> bool:
    """Results over figures printed as negatives that read naturally without the sign.

    "Cost of sales of 3,000 was 60% of sales" for (3,000), or the total of two such rows.
    """
    if isinstance(tree, Op) and tree.args[-1] == Constant(Decimal(100)):
        tree = tree.args[0]
    if not isinstance(tree, Op) or not all(isinstance(arg, Figure) for arg in tree.args):
        return False
    if tree.op == "divide":
        return True
    negative = all(figure.amount < 0 for figure in leaves(tree))
    return negative and tree.op in {"add", "table_sum", "table_average"}


@dataclass
class BoundTask:
    """The served answer contract (:class:`ledger_rag.reasoning.solver.Task`).

    A reply votes with the value of its bound program, or for no answer when it says that the
    page lacks the figures. ``bound`` keeps the first program of each value.
    """

    binder: Binder
    system_prompt: str
    bound: dict[str, Bound] = field(default_factory=dict)

    def judge(self, text: str, problem: Problem, evidence: Evidence) -> Candidate:
        if NO_ANSWER in text:
            return Candidate(None, DECLINED, DECLINED)
        try:
            bound = self.binder.bind(text)
        except BindingError as error:
            return Candidate(None, None, error.reason)
        self.bound.setdefault(bound.key, bound)
        return Candidate(bound.key, bound.key)
