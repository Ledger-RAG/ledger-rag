"""Unit-aware verification of financial programs and the answers stated from them.

The grounding check (:mod:`.grounding`) proves a program's numbers appear in the evidence.
It cannot see the errors small readers make *with* grounded numbers: adding a table in
thousands to one in millions, multiplying by ``5.2`` instead of ``0.052``, dividing by the
later year, or writing ``-5`` for a figure the filing shows as ``5``. This module executes
the program once with units attached to every value and reports each such error as a
structured :class:`Diagnostic`. It uses no model and no network, so it is safe on the
voice fast path and in self-consistency voting (:func:`guard_candidates`).

Checks (``Diagnostic.code``):

- ``scale_mix``: amounts read from different scales (thousands vs millions) are added,
  subtracted, compared or divided.
- ``percent_decimal`` / ``percent_decimal_mix``: percentage points used as a multiplier or
  divisor, or points mixed with fractions; ``bps_percent_mix`` for basis points vs percent.
- ``unit_mix``: a rate combined additively with an amount.
- ``yoy_denominator_inversion``: a change over the later period instead of the base period.
- ``change_not_computed``: a change question answered by a bare ratio (warning).
- ``sign_flip``: a sign the evidence does not support, an answer whose sign contradicts the
  program, or a stated direction (increase/decrease) that contradicts the period order.
- ``scale_mismatch`` / ``percent_scale_mismatch``: the stated answer is off from the
  program result by a power of 1000 or by a factor of 100.
- ``answer_mismatch``: the stated answer matches the program under no unit reading.

Diagnostics carry codes, step indices and numbers only: no document text, labels or
prompts, so they are safe to log. Every rule fires only when the evidence settles the fact
it needs (a unanimous scale, period or sign); an ambiguous literal produces no diagnostic.
A passing report is *not* proof of correctness, and thresholds here are proposals until
measured on a development split.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, TypeVar

from ledger_rag.generation.program import extract_numbers
from ledger_rag.reasoning.consistency import Candidate
from ledger_rag.reasoning.dsl import TABLE_OPS, Program, ProgramParseError, parse
from ledger_rag.reasoning.expression import compile_expression, is_dsl, read_program

_T = TypeVar("_T")
Severity = Literal["error", "warning"]
Dim = Literal["amount", "percent", "ratio", "bps", "count", "boolean", "constant", "unknown"]

SCALE_MULTIPLIER: Mapping[str, int] = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}
_SCALE_PATTERNS = (
    (re.compile(r"\btrillions?\b|\btn\b", re.I), "trillion"),
    (re.compile(r"\bbillions?\b|\bbn\b|\$\s?b\b", re.I), "billion"),
    (re.compile(r"\bmillions?\b|\bmm\b|\bmn\b|\$\s?m\b", re.I), "million"),
    (re.compile(r"\bthousands?\b|\b000s\b|\$\s?k\b|\(\$\s?000s?\)", re.I), "thousand"),
)
_YEAR = re.compile(r"(?<![\d.,$])((?:19|20)\d{2})(?!\d|,\d|\.\d)")
_UNIT_FACTORS = frozenset({Decimal(10**3), Decimal(10**6), Decimal(10**9)})
# Numbers a program may write without reading them from the evidence (counts, unit factors).
_PLAIN_CONSTANTS = frozenset({*(Decimal(n) for n in range(1, 13)), Decimal(100), *_UNIT_FACTORS})
_PERCENT_ASK = re.compile(r"%|\bpercent(?:age)?\b|\bper ?cent\b", re.I)
_CHANGE_ASK = re.compile(
    r"\b(?:change|changed|growth|grew|grow|increase[ds]?|decrease[ds]?|decline[ds]?|"
    r"rose|fell|y/?o/?y|year[- ]over[- ]year|q/?o/?q|compared (?:to|with)|from .{1,60} to)\b",
    re.I,
)
_SHARE_OF = re.compile(r"\b(?:percent(?:age)?|%|portion|share|fraction|ratio) of\b", re.I)
_UP = re.compile(r"\b(?:increas\w*|grew|grow\w*|rose|rise[sn]?|up|gain\w*|higher|expan\w*)\b", re.I)
_DOWN = re.compile(
    r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|down|lower|reduc\w*|contract\w*|loss)\b",
    re.I,
)
_REL_TOL = Decimal("0.01")


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity
    message: str
    step: int | None = None
    details: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "step": self.step,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class Fact:
    """A figure read from the evidence, as written (scale is a label, not applied)."""

    value: Decimal
    scale: str | None = None
    unit: Literal["percent", "bps", "currency"] | None = None
    label: str = ""
    period: str | None = None

    @property
    def negative(self) -> bool:
        return self.value < 0


@dataclass(frozen=True)
class Quantity:
    """A program value with the units the evidence gives it."""

    value: Decimal
    dim: Dim = "unknown"
    scale: str | None = None
    period: str | None = None
    evidence_sign: Literal["positive", "negative"] | None = None
    from_evidence: bool = False

    @property
    def year(self) -> int | None:
        found = _YEAR.search(self.period or "")
        return int(found.group(1)) if found else None


@dataclass(frozen=True)
class QuestionIntent:
    asks_percent: bool
    asks_change: bool
    share_of: bool
    direction: Literal["up", "down"] | None


@dataclass(frozen=True)
class AnswerClaim:
    """The final answer as stated: signed number, unit, scale and any direction word."""

    value: Decimal
    unit: Literal["percent", "bps", "currency"] | None = None
    scale: str | None = None
    direction: Literal["up", "down"] | None = None


@dataclass(frozen=True)
class UnitReport:
    diagnostics: tuple[Diagnostic, ...]
    result: Quantity | None

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.diagnostics)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "result": None
            if self.result is None
            else {
                "value": format(self.result.value.normalize(), "f"),
                "dim": self.result.dim,
                "scale": self.result.scale,
            },
        }


def detect_scale(text: str) -> str | None:
    """The reporting scale named in a caption, header or corner cell (``in millions``)."""
    for pattern, name in _SCALE_PATTERNS:
        if pattern.search(text):
            return name
    return None


def question_intent(question: str) -> QuestionIntent:
    up, down = bool(_UP.search(question)), bool(_DOWN.search(question))
    direction: Literal["up", "down"] | None = "up" if up and not down else None
    if down and not up:
        direction = "down"
    return QuestionIntent(
        asks_percent=bool(_PERCENT_ASK.search(question)),
        asks_change=bool(_CHANGE_ASK.search(question)),
        share_of=bool(_SHARE_OF.search(question)),
        direction=direction,
    )


def facts_from_table(rows: Sequence[Sequence[str]], caption: str = "") -> list[Fact]:
    """Facts from a table whose first row holds column (period) headers and first column labels."""
    if len(rows) < 2:
        return []
    header = rows[0]
    table_scale = detect_scale(" ".join([caption, *header[:1]]))
    facts: list[Fact] = []
    for row in rows[1:]:
        if not row:
            continue
        label = row[0]
        row_scale = detect_scale(label) or table_scale
        for position, cell in enumerate(row[1:], 1):
            mentions = extract_numbers(cell, include_years=False)
            if len(mentions) != 1:
                continue
            mention = mentions[0]
            head = header[position] if position < len(header) else ""
            years = _YEAR.findall(head)
            unit: Literal["percent", "bps", "currency"] | None
            if mention.unit in {"percent", "percentage_points"} or "%" in head:
                unit = "percent"
            elif mention.unit == "bps":
                unit = "bps"
            else:
                unit = "currency" if mention.unit == "currency" else None
            facts.append(
                Fact(
                    value=mention.value,
                    scale=mention.scale_word
                    if mention.scale_word in SCALE_MULTIPLIER
                    else (None if unit in {"percent", "bps"} else row_scale),
                    unit=unit,
                    label=label,
                    period=years[0] if len(set(years)) == 1 else None,
                )
            )
    return facts


def facts_from_text(texts: Sequence[str]) -> list[Fact]:
    """Facts from prose; a period is attached only when the sentence names exactly one year."""
    facts: list[Fact] = []
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            years = {int(year) for year in _YEAR.findall(sentence)}
            period = str(next(iter(years))) if len(years) == 1 else None
            for mention in extract_numbers(sentence, include_years=False):
                unit: Literal["percent", "bps", "currency"] | None
                if mention.unit in {"percent", "percentage_points"}:
                    unit = "percent"
                elif mention.unit == "bps":
                    unit = "bps"
                else:
                    unit = "currency" if mention.unit == "currency" else None
                scale = mention.scale_word if mention.scale_word in SCALE_MULTIPLIER else None
                facts.append(
                    Fact(
                        mention.value,
                        scale if unit is None or unit == "currency" else None,
                        unit,
                        period=period,
                    )
                )
    return facts


def parse_answer_claim(answer: str) -> AnswerClaim | None:
    """Read one signed number, its unit and scale from a stated answer; None if not one number."""
    mentions = extract_numbers(answer, include_years=True, loose=True)
    if len(mentions) != 1:
        return None
    mention = mentions[0]
    unit: Literal["percent", "bps", "currency"] | None = None
    if mention.unit in {"percent", "percentage_points"}:
        unit = "percent"
    elif mention.unit == "bps":
        unit = "bps"
    elif mention.unit == "currency" or mention.currency:
        unit = "currency"
    lowered = answer.lower()
    if unit is None and "percent" in lowered:
        unit = "percent"
    scale = mention.scale_word if mention.scale_word in SCALE_MULTIPLIER else detect_scale(answer)
    up, down = bool(_UP.search(answer)), bool(_DOWN.search(answer))
    direction: Literal["up", "down"] | None = None
    if up != down:
        direction = "up" if up else "down"
    return AnswerClaim(mention.value, unit, scale, direction)


def _unanimous(values: Sequence[_T]) -> _T | None:
    return values[0] if values and all(value == values[0] for value in values) else None


def _from_facts(value: Decimal, matches: Sequence[Fact], *, percent_literal: bool) -> Quantity:
    scale = _unanimous([fact.scale for fact in matches])
    period = _unanimous([fact.period for fact in matches])
    unit = _unanimous([fact.unit for fact in matches])
    signs = {"negative" if fact.negative else "positive" for fact in matches}
    sign: Literal["positive", "negative"] | None = None
    if len(signs) == 1:
        sign = "negative" if signs == {"negative"} else "positive"
    dim: Dim = "unknown"
    if percent_literal:
        dim = "ratio"  # FinQA executes ``5%`` as 0.05.
    elif unit == "percent":
        dim = "percent"
    elif unit == "bps":
        dim = "bps"
    elif matches:
        dim = "amount"
    return Quantity(
        value,
        dim,
        scale if dim == "amount" else None,
        period,
        sign,
        from_evidence=bool(matches),
    )


class _Abort(Exception):
    """Execution cannot continue (unknown row, bad reference, zero divisor)."""


class _Run:
    def __init__(self, facts: Sequence[Fact], intent: QuestionIntent) -> None:
        self.facts = facts
        self.intent = intent
        self.diagnostics: list[Diagnostic] = []
        self.steps: list[tuple[str, Quantity, Quantity | None, Quantity]] = []
        self.raw: list[tuple[str, tuple[str, str]]] = []
        self.pending_multiplier: dict[int, Diagnostic] = {}

    def add(
        self, code: str, severity: Severity, message: str, step: int | None, **details: str
    ) -> None:
        self.diagnostics.append(Diagnostic(code, severity, message, step, details))

    def operand(self, raw: str, index: int, op: str, position: int) -> Quantity:
        if raw.startswith("#"):
            ref = int(raw[1:])
            if ref >= len(self.steps):
                raise _Abort
            return self.steps[ref][3]
        if raw.startswith("const_"):
            name = raw.removeprefix("const_")
            return Quantity(Decimal(-1) if name == "m1" else Decimal(name), "constant")
        percent = raw.endswith("%")
        try:
            value = Decimal(raw.rstrip("%"))
        except InvalidOperation:
            raise _Abort from None
        matches = [fact for fact in self.facts if abs(fact.value) == abs(value)]
        if not matches and not percent and abs(value) in _PLAIN_CONSTANTS:
            return Quantity(value, "constant")
        quantity = _from_facts(value, matches, percent_literal=percent)
        if quantity.evidence_sign and not percent:
            written = "negative" if value < 0 else "positive"
            if written == "negative" and quantity.evidence_sign == "positive":
                self.add(
                    "sign_flip",
                    "warning",
                    "A negative literal where the evidence shows a positive figure",
                    index,
                    literal=raw,
                )
            elif written == "positive" and quantity.evidence_sign == "negative" and op == "add":
                self.add(
                    "sign_flip",
                    "warning",
                    "A positive literal added where the evidence shows a negative figure",
                    index,
                    literal=raw,
                )
        return quantity

    def row(self, name: str, op: str, index: int) -> Quantity:
        matches = [
            fact for fact in self.facts if fact.label.strip().lower() == name.strip().lower()
        ]
        if not matches:
            raise _Abort
        values = [fact.value for fact in matches]
        total = sum(values, Decimal(0))
        value = {
            "table_sum": total,
            "table_average": total / len(values),
            "table_max": max(values),
            "table_min": min(values),
        }[op]
        return _from_facts(value, matches, percent_literal=False)

    def scale_check(self, a: Quantity, b: Quantity, op: str, index: int) -> None:
        if a.dim == b.dim == "amount" and a.scale and b.scale and a.scale != b.scale:
            self.add(
                "scale_mix",
                "error",
                f"{op} combines amounts at different scales",
                index,
                left=a.scale,
                right=b.scale,
            )

    def additive(self, a: Quantity, b: Quantity, op: str, index: int) -> Dim:
        if "constant" in (a.dim, b.dim):
            return b.dim if a.dim == "constant" else a.dim
        dims = {a.dim, b.dim} - {"unknown"}
        if dims == {"percent", "ratio"}:
            self.add(
                "percent_decimal_mix",
                "error",
                f"{op} mixes percentage points with a fraction; divide points by 100",
                index,
            )
        elif dims & {"bps"} and dims - {"bps"} & {"percent", "ratio"}:
            self.add(
                "bps_percent_mix",
                "error",
                f"{op} mixes basis points with a percentage or fraction",
                index,
            )
        elif "amount" in dims and dims & {"percent", "ratio", "bps"}:
            self.add("unit_mix", "error", f"{op} combines an amount with a rate", index)
        self.scale_check(a, b, op, index)
        return a.dim if a.dim != "unknown" else b.dim

    def multiplicative(
        self, a: Quantity, b: Quantity, op: str, index: int
    ) -> tuple[Dim, str | None]:
        left, right = a, b
        if op == "multiply" and left.dim == "constant":
            left, right = right, left
        if right.dim == "constant":
            factor = right.value
            if op == "multiply" and factor == 100 and left.dim == "ratio":
                return "percent", None
            if op == "divide" and factor == 100 and left.dim == "percent":
                return "ratio", None
            keep = None if factor in _UNIT_FACTORS else left.scale
            return left.dim, keep
        if op == "multiply":
            if {left.dim, right.dim} & {"percent", "bps"} and "amount" in {left.dim, right.dim}:
                # Forgiven later when the product is divided by 100 (or 10,000 for bps).
                self.pending_multiplier[index] = Diagnostic(
                    "percent_decimal",
                    "error",
                    "Percentage points or bps used as a multiplier; convert to a fraction",
                    index,
                )
            if "amount" in {left.dim, right.dim} and "ratio" in {left.dim, right.dim}:
                return "amount", left.scale if left.dim == "amount" else right.scale
            if left.dim == right.dim and left.dim in {"ratio", "percent"}:
                return left.dim, None
            return "unknown", None
        if left.dim == "amount" and right.dim in {"percent", "bps"}:
            self.add(
                "percent_decimal",
                "error",
                "An amount divided by percentage points; convert to a fraction",
                index,
            )
            return "amount", left.scale
        if left.dim == right.dim and left.dim in {"amount", "percent", "ratio", "bps"}:
            self.scale_check(left, right, op, index)
            return "ratio", None
        if left.dim == "amount" and right.dim == "ratio":
            return "amount", left.scale
        return "unknown", None

    def execute(self, program: Program) -> Quantity | None:
        try:
            for index, step in enumerate(program.steps):
                self.raw.append((step.op, step.args))
                self.run_step(index, step.op, step.args)
        except (_Abort, ArithmeticError):
            return None
        for index, diagnostic in self.pending_multiplier.items():
            rescaled = any(
                op == "divide"
                and args[0] == f"#{index}"
                and args[1] in {"100", "const_100", "10000"}
                for op, args in self.raw
            )
            if not rescaled:
                self.diagnostics.append(diagnostic)
        return self.steps[-1][3] if self.steps else None

    def run_step(self, index: int, op: str, args: tuple[str, str]) -> None:
        if op in TABLE_OPS:
            quantity = self.row(args[0], op, index)
            self.steps.append((op, quantity, None, quantity))
            return
        a = self.operand(args[0], index, op, 0)
        b = self.operand(args[1], index, op, 1)
        dim: Dim
        scale: str | None = None
        if op in {"add", "subtract"}:
            dim = self.additive(a, b, op, index)
            value = a.value + b.value if op == "add" else a.value - b.value
            scale = a.scale or b.scale
            if "constant" in (a.dim, b.dim) and not (a.dim == b.dim == "constant"):
                scale = (b if a.dim == "constant" else a).scale
        elif op == "greater":
            self.additive(a, b, op, index)
            dim, value = "boolean", Decimal(int(a.value > b.value))
        elif op in {"multiply", "divide"}:
            if op == "divide" and b.value == 0:
                self.add("division_by_zero", "error", "Division by zero", index)
                raise _Abort
            dim, scale = self.multiplicative(a, b, op, index)
            value = a.value * b.value if op == "multiply" else a.value / b.value
        elif op == "exp":
            exponent = b.value
            if abs(exponent) > 10 or abs(a.value) > Decimal("1e6"):
                raise _Abort
            dim, scale = ("ratio" if a.dim in {"ratio", "percent"} else "unknown"), None
            value = Decimal(str(float(a.value) ** float(exponent)))
        else:
            raise _Abort
        self.steps.append((op, a, b, Quantity(value, dim, scale)))


def _decimal_close(a: Decimal, b: Decimal) -> bool:
    if a == b:
        return True
    return abs(a - b) <= _REL_TOL * max(abs(a), abs(b)) or abs(a - b) < Decimal("0.0051")


def _power_of_thousand(ratio: Decimal) -> bool:
    if ratio <= 0:
        return False
    exponent = math.log10(float(ratio))
    return abs(exponent) >= 2.99 and abs(exponent / 3 - round(exponent / 3)) < 0.01


def _check_periods(run: _Run) -> None:
    """Change over the later period, and period-contradicted direction words."""
    steps = run.steps
    if run.intent.asks_change and not run.intent.share_of:
        for index, (op, a, b, _result) in enumerate(steps):
            if op == "subtract" and b is not None and a.year and b.year and a.year < b.year:
                run.add(
                    "sign_flip",
                    "warning",
                    "Change computed as earlier minus later period; the sign is reversed",
                    index,
                    minuend_year=str(a.year),
                    subtrahend_year=str(b.year),
                )
    for index, (op, a, b, _result) in enumerate(steps):
        if op != "divide" or b is None or not run.intent.asks_change or run.intent.share_of:
            continue
        numerator_ref = None
        if a.dim != "constant":
            numerator_ref = next((i for i in range(index) if steps[i][3] is a), None)
        if numerator_ref is not None and steps[numerator_ref][0] == "subtract":
            new_old = steps[numerator_ref]
            first, second = new_old[1], new_old[2]
            if second is None or first.year is None or second.year is None or b.year is None:
                continue
            later = max(first.year, second.year)
            if first.year != second.year and b.year == later:
                run.add(
                    "yoy_denominator_inversion",
                    "error",
                    "Change divided by the later period instead of the base period",
                    index,
                    denominator_year=str(b.year),
                    base_year=str(min(first.year, second.year)),
                )
        elif a.year and b.year and a.dim == b.dim == "amount" and a.year != b.year:
            later_next = any(
                steps[j][0] == "subtract" and steps[j][1] is _result
                for j in range(index + 1, len(steps))
            )
            if later_next and a.year < b.year:
                run.add(
                    "yoy_denominator_inversion",
                    "error",
                    "Growth ratio is base over later period; it should be later over base",
                    index,
                    numerator_year=str(a.year),
                    denominator_year=str(b.year),
                )
    if (
        run.intent.asks_change
        and not run.intent.share_of
        and steps
        and steps[-1][0] == "divide"
        and not any(step[0] == "subtract" for step in steps)
        and steps[-1][1].dim == "amount"
        and (steps[-1][2] is not None and steps[-1][2].dim == "amount")
    ):
        run.add(
            "change_not_computed",
            "warning",
            "A change question answered with a bare ratio of two amounts",
            len(steps) - 1,
        )


def _period_change_sign(run: _Run) -> int | None:
    """Sign of (later - earlier) from the last subtract whose operands name two periods."""
    for _op, a, b, _ in reversed([s for s in run.steps if s[0] == "subtract"]):
        if b is None or a.year is None or b.year is None or a.year == b.year:
            continue
        delta = a.value - b.value
        if delta == 0:
            return 0
        later_first = a.year > b.year
        return (1 if delta > 0 else -1) * (1 if later_first else -1)
    return None


def _check_answer(run: _Run, result: Quantity, claim: AnswerClaim) -> None:
    value = result.value
    forms: dict[str, Decimal] = {"as_computed": value}
    if result.dim == "ratio":
        forms["percent_form"] = value * 100
    expected = [(name, form) for name, form in forms.items()]
    if claim.scale and result.dim == "amount" and result.scale:
        claim_abs = claim.value * SCALE_MULTIPLIER[claim.scale]
        result_abs = value * SCALE_MULTIPLIER[result.scale]
        if _decimal_close(claim_abs, result_abs):
            return
        if result_abs != 0 and claim_abs != 0 and _power_of_thousand(abs(claim_abs / result_abs)):
            run.add(
                "scale_mismatch",
                "error",
                "Stated scale does not match the evidence scale of the computed result",
                None,
                stated=claim.scale,
                evidence=result.scale,
            )
            return
    matched = [name for name, form in expected if _decimal_close(claim.value, form)]
    if matched:
        if result.dim == "ratio" and matched == ["as_computed"] and claim.unit == "percent":
            run.add(
                "percent_scale_mismatch",
                "error",
                "Answer is stated in percent but equals the unscaled fraction",
                None,
            )
        _check_direction(run, claim, result.value)
        return
    if _decimal_close(-claim.value, value):
        allowed = claim.direction == ("up" if value > 0 else "down") or (
            claim.value > 0 > value and run.intent.direction == "down"
        )
        if not allowed:
            run.add("sign_flip", "error", "Answer sign is the opposite of the program result", None)
        return
    if result.dim == "ratio" and _decimal_close(claim.value, value * 100):
        return
    if result.dim in {"percent", "amount"} and value != 0:
        ratio = abs(claim.value / value) if claim.value != 0 else Decimal(0)
        if _decimal_close(ratio, Decimal(100)) or _decimal_close(ratio * 100, Decimal(1)):
            run.add(
                "percent_scale_mismatch",
                "error",
                "Answer differs from the program result by a factor of 100",
                None,
            )
            return
        if claim.scale is None and ratio and _power_of_thousand(ratio):
            run.add(
                "scale_mismatch",
                "error",
                "Answer differs from the program result by a power of 1000",
                None,
            )
            return
    run.add(
        "answer_mismatch",
        "error",
        "The stated answer matches the program result under no unit reading",
        None,
    )


def _check_direction(run: _Run, claim: AnswerClaim, value: Decimal) -> None:
    change = _period_change_sign(run)
    if claim.direction and change:
        if (claim.direction == "up") != (change > 0):
            run.add(
                "sign_flip",
                "error",
                "Stated direction contradicts the order of the periods in the program",
                None,
                stated=claim.direction,
            )


def verify_program(
    program: Program,
    *,
    facts: Sequence[Fact],
    question: str = "",
    answer: AnswerClaim | str | None = None,
) -> UnitReport:
    """Execute ``program`` with units from ``facts`` and report unit-level errors."""
    run = _Run(facts, question_intent(question))
    if program.value is not None:
        return UnitReport((), None)
    result = run.execute(program)
    if result is None:
        return UnitReport(tuple(run.diagnostics), None)
    _check_periods(run)
    claim = parse_answer_claim(answer) if isinstance(answer, str) else answer
    if claim is not None:
        _check_answer(run, result, claim)
    # An error subsumes the weaker diagnostic with the same code and step.
    seen: set[tuple[str, int | None]] = set()
    unique: list[Diagnostic] = []
    for item in sorted(run.diagnostics, key=lambda d: d.severity != "error"):
        key = (item.code, item.step)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return UnitReport(tuple(unique), result)


def verify_expression(
    expression: str,
    *,
    facts: Sequence[Fact],
    question: str = "",
    answer: AnswerClaim | str | None = None,
) -> UnitReport:
    """Like :func:`verify_program` for an arithmetic expression or DSL text."""
    try:
        if re.search(r"program\s*[:=]", expression, re.I):
            program = read_program(expression)
        elif is_dsl(expression):
            program = parse(expression)
        else:
            program = compile_expression(expression.strip().rstrip("."))
    except ProgramParseError:
        return UnitReport(
            (Diagnostic("unparseable_program", "error", "The program could not be parsed"),), None
        )
    return verify_program(program, facts=facts, question=question, answer=answer)


def guard_candidates(
    candidates: Sequence[Candidate],
    *,
    facts: Sequence[Fact],
    question: str = "",
    answer: Callable[[Candidate], AnswerClaim | str | None] | None = None,
) -> list[Candidate]:
    """Demote samples with unit errors to invalid, so they cannot win a vote.

    Candidates keep their order; a demoted one becomes ``Candidate(program, None,
    "unit:<code>")``. Samples without a program pass through untouched.
    """
    guarded: list[Candidate] = []
    for candidate in candidates:
        if candidate.value is None or candidate.program is None:
            guarded.append(candidate)
            continue
        report = verify_expression(
            candidate.program,
            facts=facts,
            question=question,
            answer=answer(candidate) if answer else None,
        )
        errors = [item.code for item in report.diagnostics if item.severity == "error"]
        guarded.append(
            Candidate(candidate.program, None, f"unit:{errors[0]}") if errors else candidate
        )
    return guarded
