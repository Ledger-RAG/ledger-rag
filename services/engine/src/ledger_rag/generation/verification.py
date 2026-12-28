"""Deterministic numeric provenance checks and an optional model-based groundedness verifier.

Policy (documented in docs/CHAT_API.md):

* Every number in the answer, except years, citation markers, list ordinals, dates and
  filing identifiers, must match a number in the evidence cited by its own sentence
  (or, for sentences without markers, by its paragraph), or a calculator step whose
  evidence is cited there.
* Matching compares magnitudes, scale-aware (``$1.2 billion`` == ``1,200 million``), and
  tolerates the rounding implied by the answer's displayed precision, capped at
  ``max_rounding_ratio`` relative error. The sign is usually expressed in words ("a loss
  of"): a match is dropped when the wording of the evidence and of the answer put the number
  on opposite sides of zero (``generation.polarity``).
* Table values carry the scale their caption, column or row declares ("in millions"), in the
  evidence and in the answer. The answer must state it: ``$391,035`` is not ``$391,035
  million``. If the evidence states no scale, an answer that adds one is unsupported.
* Only a bare number without a currency may drop the scale word written beside it in prose
  ("120" for "USD 120 million").
* A number taken from the question is accepted only as an assumption ("if revenue grew 10%"),
  a threshold, a denied premise ("not $500 million") or the other side of a comparison that
  holds for a supported figure of the sentence. A calculation that uses such a number supports
  only sentences worded that way. Attributing it to the user ("as you stated") is not enough.
"""

import asyncio
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Protocol

import httpx
import structlog

from ledger_rag.core.config import Settings
from ledger_rag.core.models import (
    Calculation,
    CalculationKind,
    CalculationStep,
    Citation,
    Profile,
    Verification,
    VerificationReason,
    VerificationStatus,
)
from ledger_rag.generation.citations import (
    MARKER,
    Segment,
    blocks,
    citation_coverage,
    label_names,
    segments,
)
from ledger_rag.generation.polarity import polarity
from ledger_rag.generation.program import (
    CONVERSIONS,
    NumberMention,
    assumed_steps,
    evidence_numbers,
    extract_numbers,
    unparsed_numbers,
)
from ledger_rag.generation.scale import annotate, note_scale, question_scale
from ledger_rag.orchestration.activity import ActivityCallback, activity

logger = structlog.get_logger()
MAX_REPORTED_NUMBERS = 20
_PERCENT_UNITS = {"percent", "percentage_points"}
# Numbers that refer to the answer's own structure, not to reported quantities.
_STRUCTURAL = re.compile(
    r"\b(?:over|during|across|throughout|in|for|within) (?:the|this|that|these|those) "
    r"(?:(?:last|past|prior|same|full|entire) )?\d{1,2}[- ](?:year|quarter|month)s?\b"
    r"|\b(?:top|these|those|following|above|all) \d{1,2} (?:[a-z]+ )?"
    r"(?:drivers|factors|items|metrics|categories|companies|segments|years|quarters|periods|"
    r"figures|sources|reasons|points|components)\b",
    re.IGNORECASE,
)
_COUNT_WORDS = {
    word: Decimal(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}
_COUNT_WORD = re.compile(rf"\b(?:{'|'.join(_COUNT_WORDS)})\b", re.IGNORECASE)
# Wording around a number of the question that keeps it from reading as a finding. ``before``
# patterns end at the number, ``after`` patterns start behind it, and none of them reaches
# over the end of a clause: "if" in one clause does not excuse a claim in the next.
_JOINED = (
    r"(?:(?!\b(?:and|but|then|while|whereas|though|although|however)\b)[^,;:\u2013\u2014]|,(?=\d))"
)
_IF_BEFORE = re.compile(
    r"\b(?:if(?! you\b| asked\b)|(?<!by )assuming|assume|an assumed|suppos(?:e|ing)|"
    rf"hypothetical(?:ly)?)\b{_JOINED}*$",
    re.IGNORECASE,
)
_WOULD = r"(?<!as you )(?<!as one )\bwould\b"
_WOULD_BEFORE = re.compile(rf"{_WOULD}{_JOINED}*$", re.IGNORECASE)
_AT_BEFORE = re.compile(r"\b(?:at|with|under|given|on)\s+(?:an?\s+)?$", re.IGNORECASE)
_WOULD_AFTER = re.compile(  # "10% growth on 2024 revenue would add ..."
    r"\s*(?:(?!(?:was|were|is|are|has|had|and|but|which|that|as|than|if|so)\b)[\w%$.-]+\s+)"
    r"{0,10}would\b",
    re.IGNORECASE,
)
_RATE_AFTER = re.compile(  # "With 10% growth, revenue would be ..."
    r"\s*(?:[a-z]+\s+){0,2}(?:growth|increase|decrease|decline|rise|drop|change|reduction),"
    r"[^.;:]*\bwould\b",
    re.IGNORECASE,
)
_PREMISE = r"(?:assumption|scenario|hypothetical)"
_PREMISE_BEFORE = re.compile(rf"\b{_PREMISE} of\s+$", re.IGNORECASE)
_PREMISE_AFTER = re.compile(
    rf"\s*(?:(?!(?:in|under|for|at|from|to)\b)[a-z]+\s+){{0,2}}{_PREMISE}\b", re.IGNORECASE
)
_DENIED_BEFORE = re.compile(
    r"\b(?:not|rather than|instead of)\s+(?:(?:the|a|an|at|by|to)\s+){0,2}$"
    r"|(?:\bnot|n['\u2019]t) (?:match|equal|support|show|confirm|mention|state)\b"
    rf"(?:(?!\b(?:was|were|is|are)\b){_JOINED}){{0,40}}$",
    re.IGNORECASE,
)
# "above $350 million", "below the $350 million threshold": the comparison itself is checked.
_LIMIT = r"(?:threshold|cut-?off|hurdle)"
_COMPARED_BEFORE = re.compile(
    r"(?P<denied>(?:\bnot|n['\u2019]t)\s+)?"
    r"(?:(?P<more>\b(?:above|over|exceed(?:s|ed|ing)?|(?:more|greater|higher|larger) than|"
    r"at least))|(?P<less>\b(?:below|under|(?:less|lower|smaller) than|at most)))\s+"
    rf"(?P<limit>(?:the|your|this|that|an?)\s+(?:{_LIMIT}\s+of\s+)?)?$",
    re.IGNORECASE,
)
_COMPARED_AFTER = re.compile(rf"\s*(?:[\[\].,;:!?)]|by\b|{_LIMIT}\b|$)", re.IGNORECASE)
_LIMIT_AFTER = re.compile(rf"\s*(?:[a-z]+\s+)?{_LIMIT}\b", re.IGNORECASE)
_SAME_CLAUSE = re.compile(
    rf"{_JOINED}*(?:,\s*(?:which (?:is|was)\s+|well\s+|far\s+)?)?", re.IGNORECASE
)
_BY_BEFORE = re.compile(r"\bby\s+$", re.IGNORECASE)
_COMPARISON_AFTER = re.compile(
    r"\s*(?:above|below|over|under|(?:more|greater|higher|larger|less|lower|smaller) than)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericPolicy:
    relative_tolerance: Decimal = Decimal(0)
    max_rounding_ratio: Decimal = Decimal("0.05")


@dataclass(frozen=True)
class _Reference:
    mention: NumberMention | None = None
    program_value: Decimal | None = None
    program_kind: CalculationKind | None = None
    # A small count spelled out in the evidence ("two segments").
    count: Decimal | None = None
    # The passage of ``mention``, and the sign of a program result where it is certain.
    text: str = ""
    program_sign: int = 0

    @property
    def sign(self) -> int:
        return polarity(self.text, self.mention) if self.mention else self.program_sign


@dataclass
class NumericCheck:
    checked: int = 0
    unsupported: list[str] = field(default_factory=list)
    citation_coverage: float | None = None


def _half_ulp(mention: NumberMention) -> Decimal:
    return Decimal(5).scaleb(-(mention.decimals + 1))


def _close(answer: Decimal, reference: Decimal, half_ulp: Decimal, policy: NumericPolicy) -> bool:
    answer, reference = abs(answer), abs(reference)
    difference = abs(answer - reference)
    if difference == 0:
        return True
    if difference > max(half_ulp, policy.relative_tolerance * reference):
        return False
    return difference <= policy.max_rounding_ratio * reference


def _compatible(answer: NumberMention, reference: NumberMention) -> bool:
    units = {answer.unit, reference.unit} - {None}
    if units & _PERCENT_UNITS and max(*answer.factors, *reference.factors) != 1:
        return False  # "15%" is never supported by "15 million".
    return len(units) <= 1 or units <= _PERCENT_UNITS


def matches(answer: NumberMention, reference: _Reference, policy: NumericPolicy) -> bool:
    ulp = _half_ulp(answer)
    unscaled = Decimal(1) in answer.factors
    if reference.count is not None:
        bare = answer.unit is None and unscaled and not answer.decimals
        return bare and answer.value == reference.count
    if reference.mention is not None:
        evidence = reference.mention
        if not _compatible(answer, evidence):
            return False
        if any(
            _close(answer.value * mine, evidence.value * theirs, ulp * mine, policy)
            for mine in answer.factors
            for theirs in evidence.factors
        ):
            return True
        # "Revenue was 120" for "USD 120 million": no currency, no scale, so no wrong claim.
        bare = answer.unit is None and answer.factors == (Decimal(1),)
        return bare and evidence.scale != 1 and _close(answer.value, evidence.value, ulp, policy)
    value, kind = reference.program_value, reference.program_kind
    if value is None or kind is None or kind == "boolean":
        return False
    if kind == "percent":
        return answer.unit in _PERCENT_UNITS and _close(answer.value, value, ulp, policy)
    if kind == "ratio":
        if answer.unit in _PERCENT_UNITS:
            return _close(answer.value / 100, value, ulp / 100, policy)
        if answer.unit == "bps":
            return _close(answer.value / 10000, value, ulp / 10000, policy)
        # A bare multiple such as "1.25x"; never a currency or scaled amount.
        return answer.unit is None and unscaled and _close(answer.value, value, ulp, policy)
    if answer.unit in _PERCENT_UNITS or answer.unit == "bps":
        return False
    return any(
        _close(answer.value * factor, value, ulp * factor, policy) for factor in answer.factors
    )


def _signs(calculation: Calculation) -> dict[int, int]:
    """The sign of each step where it means something.

    ``subtract`` may take its arguments in either order, so neither its sign nor that of a
    step built on it says which way a figure moved.
    """
    signs: dict[int, int] = {}
    for step in calculation.steps:
        open_order = step.op == "subtract" or any(
            operand.step is not None and not signs.get(operand.step) for operand in step.operands
        )
        value = Decimal(step.result)
        signs[step.index] = 0 if open_order else (value > 0) - (value < 0)
    return signs


def _converts_units(step: CalculationStep) -> bool:
    """A step that only divides or multiplies an amount by 1,000 or 1,000,000.

    Amounts are already compared in base units, so its result supports nothing new; read as
    an amount it would "verify" a figure that is wrong by that factor.
    """
    return (
        step.op in {"multiply", "divide"}
        and step.kind in {"currency", "amount"}
        and any(
            operand.kind == "constant"
            and operand.quote is None
            and Decimal(operand.value) in CONVERSIONS
            for operand in step.operands
        )
    )


def _answer_numbers(content: str, question: str, names: Collection[str]) -> list[NumberMention]:
    mentions = annotate(content, extract_numbers(content, loose=True))
    noted = next(
        (
            word
            for block in blocks(content, names)
            if not block.claim and (word := note_scale(MARKER.sub("", block.text)))
        ),
        None,
    )
    asked = question_scale(question)

    def scaled(mention: NumberMention) -> NumberMention:
        if (
            mention.scale != 1
            or mention.inherited is not None
            or mention.unit not in {None, "currency"}
            or mention.row_kind is not None
            or mention.year_like
        ):
            return mention
        # "All amounts in millions." above "Net sales were 391,035"; small bare numbers count.
        if noted and (mention.unit == "currency" or mention.value >= 1000):
            return replace(mention, basis="stated", inherited=noted)
        # "What was revenue in USD millions?" - "$391,035" then answers in millions.
        return replace(mention, basis="either", inherited=asked) if asked else mention

    return [scaled(mention) for mention in mentions]


def _comparison_holds(
    segment: Segment, mention: NumberMention, supported: Sequence[NumberMention]
) -> bool:
    """Whether the sentence compares ``mention`` correctly with the figure just before it."""
    start = mention.start - segment.start
    after = segment.text[mention.end - segment.start :]
    match = _COMPARED_BEFORE.search(segment.text[:start])
    if match is None or not (_COMPARED_AFTER.match(after) or _LIMIT_AFTER.match(after)):
        return False
    limit = match["limit"] or ""
    if limit and not (re.search(_LIMIT, limit, re.IGNORECASE) or _LIMIT_AFTER.match(after)):
        return False  # "lower than the $500 million reported in 2023" states a fact.
    earlier = [figure for figure in supported if figure.end <= mention.start]
    if not earlier or earlier[-1].unit != mention.unit:
        return False
    figure = earlier[-1]
    if not _SAME_CLAUSE.fullmatch(segment.text[figure.end - segment.start : match.start()]):
        return False  # another subject's figure
    above = (match["more"] is not None) != (match["denied"] is not None)
    if above:
        return figure.absolute >= mention.absolute
    return figure.absolute <= mention.absolute


def _is_premise(mention: NumberMention, segment: Segment) -> bool:
    """Whether a number of the question is assumed or denied and not stated as a fact."""
    before = segment.text[: mention.start - segment.start]
    after = segment.text[mention.end - segment.start :]
    return bool(
        _IF_BEFORE.search(before)
        or (_AT_BEFORE.search(before) and _WOULD_BEFORE.search(before))
        or _WOULD_AFTER.match(after)
        or (_AT_BEFORE.search(before) and _RATE_AFTER.match(after))
        or _PREMISE_BEFORE.search(before)
        or _PREMISE_AFTER.match(after)
        or _DENIED_BEFORE.search(before)
    )


def _is_conditional(mention: NumberMention, segment: Segment, compared: bool) -> bool:
    """Whether a result computed from a number of the question is worded as conditional."""
    before = segment.text[: mention.start - segment.start]
    after = segment.text[mention.end - segment.start :]
    if _WOULD_BEFORE.search(before) or _IF_BEFORE.search(before):
        return True
    # "exceeds $350 million by 11.7%", "11.7% above the $350 million threshold"
    return compared and bool(_BY_BEFORE.search(before) or _COMPARISON_AFTER.match(after))


def check_numbers(
    content: str,
    citations: Sequence[Citation],
    calculations: Sequence[Calculation],
    policy: NumericPolicy,
    question: str = "",
) -> NumericCheck:
    by_id = {citation.id: citation for citation in citations}
    names = label_names(citation.title for citation in citations)
    parts = segments(content, names)
    cited = {identifier for part in parts for identifier in part.citation_ids}
    evidence: dict[str, list[_Reference]] = {
        citation.id: [
            # Full dates are masked by extraction; a bare "2012" table cell stays a value.
            *(
                _Reference(mention=m, text=citation.quote)
                for m in evidence_numbers(citation, loose=True)
            ),
            *(
                _Reference(count=_COUNT_WORDS[word.lower()])
                for word in set(_COUNT_WORD.findall(citation.quote))
            ),
        ]
        for citation in citations
        if citation.id in cited
    }
    # Each step supports only sentences citing that step's own evidence lineage.
    programs = [
        (
            frozenset(step.citation_ids),
            _Reference(
                program_value=Decimal(step.result),
                program_kind=step.kind,
                program_sign=signs[step.index],
            ),
            step.index in hypothetical,
        )
        for calculation in calculations
        for hypothetical, signs in [(assumed_steps(calculation), _signs(calculation))]
        for step in calculation.steps
        if step.evidence_backed
        and step.citation_ids
        and step.kind not in {None, "boolean"}
        and not _converts_units(step)
    ]
    check = NumericCheck(citation_coverage=citation_coverage(content, names))
    numbers = _answer_numbers(content, question, names)
    asked = extract_numbers(question, include_years=False, loose=True)
    structural = [match.span() for match in _STRUCTURAL.finditer(content)]
    outside = {mention.core_start for mention in numbers if not mention.year_like}
    for segment in parts:
        end = segment.start + len(segment.text)
        references: list[_Reference] = []
        for citation_id in sorted(segment.citation_ids):
            references.extend(evidence.get(citation_id, []))
        premised: list[_Reference] = []
        for citation_ids, result, hypothetical in programs:
            if citation_ids & segment.citation_ids:
                (premised if hypothetical else references).append(result)
        supported: list[NumberMention] = []
        missing: list[NumberMention] = []
        for mention in (m for m in numbers if segment.start <= m.core_start < end):
            outside.discard(mention.core_start)
            if mention.year_like or any(
                start <= mention.core_start and mention.core_end <= stop
                for start, stop in structural
            ):
                continue
            check.checked += 1
            matching = [r for r in references if matches(mention, r, policy)]
            sign = polarity(content, mention) if matching else 0
            found = any(sign * reference.sign >= 0 for reference in matching)
            (supported if found else missing).append(mention)
        questioned = [
            mention
            for mention in missing
            if any(
                mention.unit == other.unit and matches(mention, _Reference(mention=other), policy)
                for other in asked
            )
        ]
        compared = [m for m in questioned if _comparison_holds(segment, m, supported)]
        unexplained = [
            mention
            for mention in missing
            if mention not in compared
            and not (mention in questioned and _is_premise(mention, segment))
            and not (
                any(matches(mention, reference, policy) for reference in premised)
                and _is_conditional(mention, segment, bool(compared))
            )
        ]
        for mention in unexplained:
            if len(check.unsupported) < MAX_REPORTED_NUMBERS:
                check.unsupported.append(mention.text[:64])
        # Digits in a layout the extractor cannot read ("87,5%", "\u20ac1.234,5") are
        # never silently skipped: they cannot be verified, so they are unsupported.
        quotes = [by_id[cid].quote for cid in segment.citation_ids if cid in by_id]
        for text in unparsed_numbers(segment.text, extract_numbers(segment.text, loose=True)):
            check.checked += 1
            # Copied verbatim from a cited quote ("87,5%" in a 20-F): supported as written.
            if any(_verbatim(text, quote) for quote in quotes):
                continue
            if len(check.unsupported) < MAX_REPORTED_NUMBERS:
                check.unsupported.append(text[:64])
    for mention in numbers:  # Text that needs no citation must not hold a figure either.
        if mention.core_start in outside and len(check.unsupported) < MAX_REPORTED_NUMBERS:
            check.checked += 1
            check.unsupported.append(mention.text[:64])
    return check


def _verbatim(token: str, quote: str) -> bool:
    return re.search(r"(?<![\d.,])" + re.escape(token) + r"(?![\d]|[.,]\d)", quote) is not None


@dataclass(frozen=True)
class GroundednessResult:
    score: float
    unsupported_spans: list[str]


class GroundednessVerifier(Protocol):
    name: str

    async def verify(
        self, *, question: str, contexts: list[str], answer: str
    ) -> GroundednessResult: ...

    async def close(self) -> None: ...


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_span(span: Any) -> bool:
    return (
        isinstance(span, dict)
        and _number(span.get("start"))
        and _number(span.get("end"))
        and isinstance(span.get("text", ""), str)
    )


class HttpGroundednessVerifier:
    """Client for compute/verifier.py (LettuceDetect behind bearer auth)."""

    def __init__(self, url: str, api_key: str, timeout_seconds: float, name: str) -> None:
        self.name = name
        self._url = url.rstrip("/") + "/v1/verify"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 2.0)),
            follow_redirects=False,
        )

    async def verify(
        self, *, question: str, contexts: list[str], answer: str
    ) -> GroundednessResult:
        response = await self._client.post(
            self._url,
            json={"question": question, "contexts": contexts, "answer": answer},
            headers=self._headers,
        )
        response.raise_for_status()
        data: Any = response.json()
        score = data["supported_score"]
        spans = data.get("unsupported_spans", [])
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
            or not isinstance(spans, list)
            or not all(_valid_span(span) for span in spans)
        ):
            raise ValueError("Invalid verifier response")
        return GroundednessResult(
            score=float(score),
            unsupported_spans=[str(span.get("text", ""))[:200] for span in spans[:10]],
        )

    async def close(self) -> None:
        await self._client.aclose()


def make_groundedness_verifier(settings: Settings) -> GroundednessVerifier | None:
    if settings.groundedness_verifier == "off" or not settings.groundedness_verifier_url:
        return None
    key = settings.groundedness_verifier_api_key
    return HttpGroundednessVerifier(
        settings.groundedness_verifier_url,
        key.get_secret_value() if key else "",
        settings.groundedness_verifier_timeout_seconds,
        settings.groundedness_verifier,
    )


class AnswerVerifier:
    """Deterministic checks for every profile; the optional model verifier is chat-only."""

    def __init__(self, settings: Settings, model: GroundednessVerifier | None = None) -> None:
        self.mode = settings.verification_mode
        self.policy = NumericPolicy(
            relative_tolerance=Decimal(str(settings.verification_relative_tolerance)),
            max_rounding_ratio=Decimal(str(settings.verification_max_rounding_ratio)),
        )
        self.model = model
        self.min_score = settings.groundedness_verifier_min_score
        self.timeout = settings.groundedness_verifier_timeout_seconds

    def _outcome(self, reasons: Sequence[VerificationReason]) -> VerificationStatus:
        if not reasons:
            return "verified"
        return "failed" if self.mode == "enforce" else "unverified"

    def check(
        self,
        content: str,
        citations: Sequence[Citation],
        calculations: Iterable[Calculation],
        question: str = "",
    ) -> Verification:
        if self.mode == "off" or not content:
            return Verification(status="skipped", mode=self.mode)
        result = check_numbers(content, citations, list(calculations), self.policy, question)
        reasons: list[VerificationReason] = ["unsupported_numbers"] if result.unsupported else []
        return Verification(
            status=self._outcome(reasons),
            mode=self.mode,
            checked_numbers=result.checked,
            unsupported_numbers=result.unsupported,
            reasons=reasons,
        )

    async def verify_model(
        self,
        verification: Verification,
        *,
        content: str,
        question: str,
        citations: Sequence[Citation],
        profile: Profile,
        on_activity: ActivityCallback | None,
    ) -> Verification:
        if (
            self.model is None
            or profile != Profile.CHAT
            or verification.status != "verified"
            or not content
        ):
            return verification
        async with activity(
            on_activity,
            "validation",
            kind="grounding_verification",
            span_name="rag.verifier",
        ) as span:
            try:
                async with asyncio.timeout(self.timeout):
                    result = await self.model.verify(
                        question=question,
                        contexts=[citation.quote for citation in citations],
                        answer=MARKER.sub("", content),
                    )
            except Exception as exc:
                # Fail open to the deterministic result; never block answers on the verifier.
                # Only the exception class is logged: messages may echo remote content.
                logger.warning("groundedness_verifier_unavailable", error_class=type(exc).__name__)
                span.set_attribute("rag.verifier.available", False)
                return verification.model_copy(
                    update={"verifier": self.model.name, "reasons": ["verifier_unavailable"]}
                )
            span.set_attribute("rag.verifier.available", True)
            span.set_attribute("rag.verifier.score", result.score)
        reasons: list[VerificationReason] = (
            [] if result.score >= self.min_score else ["verifier_below_threshold"]
        )
        return verification.model_copy(
            update={
                "status": self._outcome(reasons),
                "reasons": reasons,
                "verifier": self.model.name,
                "verifier_score": round(result.score, 4),
            }
        )

    async def close(self) -> None:
        if self.model is not None:
            await self.model.close()
