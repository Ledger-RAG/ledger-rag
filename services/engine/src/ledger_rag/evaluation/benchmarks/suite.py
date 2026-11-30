"""Unified financial-QA benchmark schema, metrics, ablation runner and leaderboard report.

One normalized item/prediction pair covers FinQA, TAT-QA, DocFinQA / SEC-QA style data
and the repository's own :class:`QAItem` records, so every system arm is scored by
the same code:

- **Numeric answers** (:func:`numeric_match`): values are normalized to a canonical unit
  before comparison, with explicit scale words (thousand / million / billion), ``%``,
  basis points (``bps``) and sign conventions ("(1,234)", "-1,234", "decrease of 5").
  ``exact`` requires the difference to be within half a unit of the gold's last decimal
  place *and* within the relative tolerance; ``tolerant`` is the relative tolerance alone,
  so ``exact`` implies ``tolerant``. A wrong scale, a percent/fraction slip and a sign
  flip are *not* matches; they are named diagnostics, so error classes can be counted
  separately.
- **Retrieval** (:func:`retrieval_metrics`): Recall@k, Hit@k, MRR and NDCG@k with binary
  relevance over ranked chunk or document IDs.
- **Citations** (:func:`citation_metrics`): precision and recall of cited IDs.
- **Calibration** (:func:`calibration_metrics`): ECE and Brier score of confidence against
  correctness, selective accuracy and AURC, over *answered* items only; an abstention
  carries no confidence claim. **Abstention** (:func:`abstention_metrics`) is reported
  separately: rates on answerable and unanswerable items, abstention precision and
  recall. An abstention on an unanswerable item is correct.
- **Arms** (:func:`run_arms`): arms receive a frozen :class:`BenchmarkQuery`, the item
  stripped of its gold answer, program and gold evidence IDs.
- **Intervals** (:func:`evaluate_arm`, :func:`compare_arms`): cluster bootstrap and paired
  cluster differences from :mod:`ledger_rag.evaluation.uncertainty`; items from one filing
  share a cluster.
- **Report** (:func:`render_markdown`, :func:`render_json`): a leaderboard carrying a
  ``provenance`` label. Results are never mixed: ``fixture`` (synthetic golden data run
  in CI), ``measured`` (run by this repository on a stated split) and ``reported``
  (copied from a paper or model card) are different claims and are labelled as such.

Selecting an arm on a ``test`` split invalidates it as a held-out measurement, so
reports that include test items carry an explicit warning.
"""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ledger_rag.evaluation.datasets.schema import QAItem
from ledger_rag.evaluation.scoring import normalize_text
from ledger_rag.evaluation.uncertainty import (
    paired_cluster_difference,
    risk_coverage,
    summarize_rows,
)
from ledger_rag.generation.program import extract_numbers

BenchmarkName = Literal[
    "finqa", "tatqa", "docfinqa", "secqa", "sec_filing", "convfinqa", "financebench", "golden"
]
Provenance = Literal["fixture", "measured", "reported"]
SCALE_MULTIPLIER: Mapping[str, Decimal] = {
    "thousand": Decimal(10**3),
    "million": Decimal(10**6),
    "billion": Decimal(10**9),
    "trillion": Decimal(10**12),
}
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_COVERAGES: tuple[float, ...] = (0.5, 0.8, 1.0)
_CITATION_MARK = re.compile(r"\[C\d+\]", re.I)
_NEGATIVE_WORDS = re.compile(
    r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|reduc\w*|loss(?:es)?|negative|down)\b", re.I
)
_POSITIVE_WORDS = re.compile(r"\b(?:increas\w*|rose|rise[sn]?|grew|growth|gain\w*|up)\b", re.I)
_SIGNED_QUESTION = re.compile(r"\b(?:change[sd]?|difference|delta|variance|growth)\b", re.I)
_PERCENT_WORDS = re.compile(r"%|\bpercent(?:age)?\b|\bper ?cent\b", re.I)
_SCALE_WORD = re.compile(r"\b(thousand|million|billion|trillion)s?\b", re.I)


# --------------------------------------------------------------------------- schema


class BenchmarkItem(BaseModel):
    """One question with its gold answer and evidence, independent of the source dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    benchmark: BenchmarkName
    split: str = Field(min_length=1)
    question: str = Field(min_length=1)
    gold_answer: str = ""
    answer_type: Literal["number", "percent", "span", "multi_span", "yes_no", "text"] = "number"
    scale: str | None = None
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_unit_ids: list[str] = Field(default_factory=list)
    program: str | None = None
    answerable: bool = True
    # Items of one report share failures; the bootstrap resamples whole clusters.
    cluster: str = Field(min_length=1)

    @property
    def relevant_ids(self) -> frozenset[str]:
        return frozenset(self.gold_unit_ids or self.gold_doc_ids)

    def query(self) -> "BenchmarkQuery":
        """The gold-stripped view a system arm is allowed to see."""
        return BenchmarkQuery(
            id=self.id, question=self.question, benchmark=self.benchmark, split=self.split
        )


class BenchmarkQuery(BaseModel):
    """What an arm may see of an item: no gold answer, program or gold evidence IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    benchmark: BenchmarkName
    split: str = Field(min_length=1)


class BenchmarkPrediction(BaseModel):
    """What one system arm produced for one item."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    answer: str = ""
    abstained: bool = False
    confidence: float | None = Field(default=None, ge=0, le=1)
    cited_ids: list[str] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)


def _cluster_from_filename(name: str) -> str:
    parts = name.split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else name


def from_finqa(record: Mapping[str, Any], split: str = "dev") -> BenchmarkItem:
    """Official FinQA JSON record (``qa`` block, ``filename``, ``gold_inds``)."""
    qa = record["qa"]
    filename = str(record.get("filename") or record["id"])
    answer = str(qa.get("answer") or "").strip()
    if not answer and qa.get("exe_ans") not in (None, ""):
        answer = str(qa["exe_ans"])
    gold_inds = qa.get("gold_inds") or {}
    percent = answer.endswith("%")
    return BenchmarkItem(
        id=str(record["id"]),
        benchmark="finqa",
        split=split,
        question=str(qa["question"]),
        gold_answer=answer,
        answer_type="percent" if percent else "number",
        gold_doc_ids=[filename],
        gold_unit_ids=[f"{filename}#{key}" for key in sorted(gold_inds)],
        program=qa.get("program") or None,
        cluster=_cluster_from_filename(filename),
    )


def from_tatqa(
    context: Mapping[str, Any], question: Mapping[str, Any], split: str = "dev"
) -> BenchmarkItem:
    """One TAT-QA question of a context (a table plus its paragraphs)."""
    uid = str(context["table"]["uid"])
    document = f"tatqa/{uid}"
    answer = question.get("answer", "")
    text = " | ".join(str(part) for part in answer) if isinstance(answer, list) else str(answer)
    kind = str(question.get("answer_type", "span"))
    answer_type: Literal["number", "percent", "span", "multi_span", "yes_no", "text"]
    if kind == "multi-span":
        answer_type = "multi_span"
    elif kind in {"arithmetic", "count"}:
        answer_type = "percent" if question.get("scale") == "percent" else "number"
    else:
        answer_type = "span"
    paragraphs = [f"{document}#p{order}" for order in question.get("rel_paragraphs", [])]
    return BenchmarkItem(
        id=str(question["uid"]),
        benchmark="tatqa",
        split=split,
        question=str(question["question"]),
        gold_answer=text,
        answer_type=answer_type,
        scale=str(question["scale"]) if question.get("scale") else None,
        gold_doc_ids=[document],
        gold_unit_ids=paragraphs,
        program=question.get("derivation") or None,
        cluster=uid,
    )


def _first(record: Mapping[str, Any], names: Sequence[str], default: Any = "") -> Any:
    lowered = {key.lower(): value for key, value in record.items()}
    for name in names:
        if name.lower() in lowered and lowered[name.lower()] not in (None, ""):
            return lowered[name.lower()]
    return default


def from_docfinqa(
    record: Mapping[str, Any], split: str = "dev", benchmark: BenchmarkName = "docfinqa"
) -> BenchmarkItem:
    """DocFinQA / SEC-QA style record: a question over one long filing.

    Field names are matched case-insensitively against common aliases
    (question/q, answer/gold/label, doc_id/filing/filename/url, program/derivation).
    Upstream releases differ; the adapter is checked against the schema above, not
    against any specific upstream file.
    """
    question = str(_first(record, ("question", "q")))
    if not question:
        raise ValueError("record has no question")
    context = str(_first(record, ("context", "document", "text")))
    doc = str(_first(record, ("doc_id", "filing", "filename", "document_id", "url")))
    if not doc:
        doc = "doc-" + hashlib.sha256(context.encode()).hexdigest()[:12]
    identity = str(_first(record, ("id", "uid")))
    if not identity:
        identity = hashlib.sha256(f"{doc}\0{question}".encode()).hexdigest()[:16]
    answer = str(_first(record, ("answer", "gold", "label", "gold_answer")))
    return BenchmarkItem(
        id=identity,
        benchmark=benchmark,
        split=split,
        question=question,
        gold_answer=answer,
        answer_type="percent" if answer.endswith("%") else "number",
        gold_doc_ids=[doc],
        program=str(_first(record, ("program", "derivation"), "")) or None,
        cluster=_cluster_from_filename(doc),
    )


def from_qa_item(item: QAItem) -> BenchmarkItem:
    """A repository :class:`QAItem` (ConvFinQA, TAT-QA, FinanceBench) as a benchmark item."""
    return BenchmarkItem(
        id=item.id,
        benchmark=item.dataset,
        split=item.split,
        question=item.question,
        gold_answer=item.answer,
        answer_type=item.answer_type,
        scale=item.scale,
        gold_doc_ids=list(item.gold_document_ids),
        gold_unit_ids=list(item.gold_unit_ids),
        program=item.program,
        cluster=item.gold_document_ids[0],
    )


# ------------------------------------------------------------------- numeric answers


@dataclass(frozen=True)
class Quantity:
    """A parsed numeric answer in canonical form.

    ``kind`` is ``percent`` (``value`` in percentage points; bps are divided by 100),
    ``amount`` (``value`` in base units after applying scale words and currency) or
    ``number`` (a bare value). ``scale`` is the scale word the text used, if any.
    """

    value: Decimal
    kind: Literal["percent", "amount", "number"]
    scale: str | None
    decimals: int
    explicit_sign: bool


def parse_quantity(text: str, *, infer_sign: bool = True) -> Quantity | None:
    """One number with unit and sign from an answer string; None for zero or several.

    With ``infer_sign`` a direction word in prose ("fell", "loss", "decreased") makes the
    value negative; without it only an explicit minus sign or parentheses do.
    """
    cleaned = _CITATION_MARK.sub(" ", text.replace("−", "-").replace("–", "-"))
    mentions = extract_numbers(cleaned, include_years=True, loose=True)
    if len(mentions) != 1:
        return None
    mention = mentions[0]
    value = mention.value
    explicit_sign = value < 0
    if infer_sign and not explicit_sign:
        negative, positive = _NEGATIVE_WORDS.search(cleaned), _POSITIVE_WORDS.search(cleaned)
        if negative and not positive:
            value, explicit_sign = -value, True
    kind: Literal["percent", "amount", "number"]
    if mention.unit == "bps":
        return Quantity(value / 100, "percent", None, mention.decimals + 2, explicit_sign)
    if mention.unit in {"percent", "percentage_points"} or _PERCENT_WORDS.search(cleaned):
        return Quantity(value, "percent", None, mention.decimals, explicit_sign)
    scale_word = mention.scale_word if mention.scale_word in SCALE_MULTIPLIER else None
    if scale_word is None:
        found = _SCALE_WORD.search(cleaned)
        scale_word = found.group(1).lower() if found else None
    multiplier = SCALE_MULTIPLIER.get(scale_word or "", Decimal(1))
    kind = "amount" if mention.unit == "currency" or mention.currency or scale_word else "number"
    return Quantity(value * multiplier, kind, scale_word, mention.decimals, explicit_sign)


@dataclass(frozen=True)
class NumericMatch:
    exact: bool
    tolerant: bool
    diagnostics: tuple[str, ...] = ()


def _round(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _power_of_thousand(ratio: Decimal) -> bool:
    if ratio <= 0:
        return False
    exponent = math.log10(float(ratio))
    return abs(exponent) >= 2.99 and abs(exponent / 3 - round(exponent / 3)) < 0.01


def numeric_match(
    prediction: str,
    gold: str,
    *,
    scale: str | None = None,
    rel_tol: float = 0.01,
    sign_insensitive: bool = False,
    question: str | None = None,
) -> NumericMatch:
    """Compare a predicted and a gold numeric answer after unit normalization.

    Units: a percent gold needs a percent (or unitless, read as points) prediction; an
    amount gold accepts a prediction in base units or in the gold's own scale (``5.2``
    for ``$5.2 million``, as TAT-QA scores). A unitless fraction for a percent gold,
    a wrong power-of-1000 scale and an opposite sign are reported as diagnostics
    (``percent_scale_error``, ``scale_error``, ``sign_error``) and never match.
    ``scale`` is the dataset's scale label for a bare gold number. A bare gold number
    also accepts the prediction's value before its scale word (``$380 million`` for
    ``380``).

    ``exact`` needs a difference within half a unit of the gold's last decimal place and
    within ``rel_tol``, so it never holds when ``tolerant`` does not. A negative sign is
    read from prose direction words ("fell", "loss") only when the gold is itself signed
    or ``question`` asks for a change; otherwise ``revenue fell to 5.2`` matches ``5.2``.
    """
    target = parse_quantity(gold)
    if target is None:
        return NumericMatch(False, False, ("unparsed",))
    signed = target.explicit_sign or bool(question and _SIGNED_QUESTION.search(question))
    answer = parse_quantity(prediction, infer_sign=signed)
    if answer is None:
        return NumericMatch(False, False, ("unparsed",))
    if target.kind == "number" and scale is not None and scale in SCALE_MULTIPLIER:
        target = Quantity(
            target.value * SCALE_MULTIPLIER[scale], "amount", scale, target.decimals, False
        )
    elif target.kind == "number" and scale in {"percent", "%"}:
        target = Quantity(target.value, "percent", None, target.decimals, False)
    if (target.kind == "percent" and answer.kind == "amount") or (
        target.kind != "percent" and answer.kind == "percent"
    ):
        return NumericMatch(False, False, ("unit_error",))
    unit = (
        SCALE_MULTIPLIER[target.scale] if target.kind == "amount" and target.scale else Decimal(1)
    )
    expected = target.value / unit
    # A scale-less number for a scaled amount is read in the gold's own scale.
    candidates = [answer.value / unit]
    if answer.kind == "number" and unit != 1:
        candidates.append(answer.value)
    elif answer.scale and target.kind == "number" and target.scale is None:
        # A bare gold number carries no scale: "$380 million" may mean the stated 380.
        candidates.append(answer.value / SCALE_MULTIPLIER[answer.scale])
    places = target.decimals
    tolerance = Decimal(str(rel_tol)) * abs(expected)
    half_unit = Decimal(5) * Decimal(1).scaleb(-places - 1)

    def gap(got: Decimal) -> Decimal:
        return abs(abs(got) - abs(expected)) if sign_insensitive else abs(got - expected)

    # Exact is the stricter band: within the gold's precision and within rel_tol.
    if any(gap(got) <= min(half_unit, tolerance) for got in candidates):
        return NumericMatch(True, True)
    got = candidates[0]
    close = any(gap(c) <= tolerance for c in candidates)
    diagnostics: list[str] = []
    if expected != 0 and got != 0:
        if _round(got, places) == _round(-expected, places):
            diagnostics.append("sign_error")
        else:
            ratio = abs(got / expected)
            if abs(ratio - 100) < Decimal("0.5") or abs(ratio - Decimal("0.01")) < Decimal(
                "0.0005"
            ):
                diagnostics.append("percent_scale_error")
            elif _power_of_thousand(ratio) or _power_of_thousand(1 / ratio):
                diagnostics.append("scale_error")
    return NumericMatch(False, close, tuple(diagnostics))


_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def _spans(text: str) -> list[str]:
    """DROP-style normalized spans (articles and punctuation dropped), order-insensitive."""
    parts = [normalize_text(part) for part in text.split("|")]
    return sorted(" ".join(_ARTICLES.sub(" ", part).split()) for part in parts if part)


def answer_correct(item: BenchmarkItem, prediction: BenchmarkPrediction) -> NumericMatch:
    """Score one prediction. Unanswerable items are correct only when the system abstains."""
    if not item.answerable:
        return NumericMatch(prediction.abstained, prediction.abstained)
    if prediction.abstained or not prediction.answer.strip():
        return NumericMatch(False, False, ("abstained",))
    if item.answer_type in {"number", "percent"}:
        return numeric_match(
            prediction.answer, item.gold_answer, scale=item.scale, question=item.question
        )
    same = _spans(prediction.answer) == _spans(item.gold_answer)
    return NumericMatch(same, same)


# ------------------------------------------------------------------------- retrieval


def retrieval_metrics(
    ranked: Sequence[str], relevant: Collection[str], ks: Sequence[int] = DEFAULT_KS
) -> dict[str, float | None]:
    """Recall@k, Hit@k, MRR and NDCG@k (binary relevance); None when nothing is relevant."""
    names = (
        [f"recall@{k}" for k in ks] + [f"hit@{k}" for k in ks] + [f"ndcg@{k}" for k in ks] + ["mrr"]
    )
    if not relevant:
        return dict.fromkeys(names)
    gold = set(relevant)
    unique = list(dict.fromkeys(ranked))
    out: dict[str, float | None] = {}
    for k in ks:
        top = unique[:k]
        found = sum(item in gold for item in top)
        out[f"recall@{k}"] = found / len(gold)
        out[f"hit@{k}"] = float(found > 0)
        dcg = sum(1 / math.log2(rank + 1) for rank, item in enumerate(top, 1) if item in gold)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
        out[f"ndcg@{k}"] = dcg / ideal
    first = next((rank for rank, item in enumerate(unique, 1) if item in gold), None)
    out["mrr"] = 1 / first if first else 0.0
    return out


def citation_metrics(cited: Sequence[str], gold: Collection[str]) -> dict[str, float | None]:
    """Precision of cited IDs and recall of gold IDs; None when ineligible."""
    if not gold:
        return {"citation_precision": None, "citation_recall": None}
    unique = list(dict.fromkeys(cited))
    hits = sum(item in set(gold) for item in unique)
    return {
        "citation_precision": hits / len(unique) if unique else None,
        "citation_recall": hits / len(set(gold)),
    }


# ------------------------------------------------------------------------ calibration


def calibration_metrics(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    bins: int = 10,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """ECE (equal-width bins), Brier score and selective accuracy at coverage levels.

    Callers pass answered items only: an abstention makes no confidence claim, so scoring
    it as a zero-confidence "correct" or "incorrect" decision would distort every metric.
    """
    if len(confidences) != len(correct):
        raise ValueError("Each confidence needs a correctness label")
    if bins < 1 or any(not 0 <= c <= 1 for c in confidences):
        raise ValueError("Require positive bins and confidences in [0, 1]")
    if not confidences:
        return {"n": 0, "ece": None, "brier": None, "selective": {}, "aurc": None}
    total = len(confidences)
    ece = 0.0
    populated: list[dict[str, float]] = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            i
            for i, c in enumerate(confidences)
            if low <= c < high or (index == bins - 1 and c == 1.0)
        ]
        if not members:
            continue
        accuracy = sum(correct[i] for i in members) / len(members)
        mean_conf = sum(confidences[i] for i in members) / len(members)
        ece += len(members) / total * abs(accuracy - mean_conf)
        populated.append(
            {"low": low, "n": len(members), "accuracy": accuracy, "confidence": mean_conf}
        )
    brier = sum((c - float(ok)) ** 2 for c, ok in zip(confidences, correct, strict=True)) / total
    curve = risk_coverage(confidences, correct, points=coverages)
    return {
        "n": total,
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "bins": populated,
        "selective": {f"{point['coverage']:.2f}": point["accuracy"] for point in curve["curve"]},
        "aurc": curve["aurc"],
    }


def abstention_metrics(
    items: Sequence[BenchmarkItem], predictions: Sequence[BenchmarkPrediction]
) -> dict[str, float | None]:
    """Abstention rates, precision and recall, separate from answer calibration.

    ``abstain_rate_answerable`` is the cost (refusing answerable questions) and
    ``abstain_rate_unanswerable`` the benefit; the latter is also the abstention recall.
    Precision is the share of abstentions that were on unanswerable items.
    """
    pairs = list(zip(items, predictions, strict=True))
    answerable = [p.abstained for i, p in pairs if i.answerable]
    unanswerable = [p.abstained for i, p in pairs if not i.answerable]
    abstained = [i for i, p in pairs if p.abstained]
    return {
        "abstain_rate": len(abstained) / len(pairs) if pairs else None,
        "abstain_rate_answerable": sum(answerable) / len(answerable) if answerable else None,
        "abstain_rate_unanswerable": sum(unanswerable) / len(unanswerable)
        if unanswerable
        else None,
        "abstention_precision": sum(not i.answerable for i in abstained) / len(abstained)
        if abstained
        else None,
        "abstention_recall": sum(unanswerable) / len(unanswerable) if unanswerable else None,
    }


# ------------------------------------------------------------------------ evaluation


@dataclass
class ArmResult:
    name: str
    rows: dict[str, dict[str, float | None]]
    clusters: dict[str, str]
    summary: dict[str, Any]
    calibration: dict[str, Any]
    abstention: dict[str, float | None]
    diagnostics: dict[str, int]
    n_items: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def evaluate_item(
    item: BenchmarkItem, prediction: BenchmarkPrediction, ks: Sequence[int] = DEFAULT_KS
) -> tuple[dict[str, float | None], NumericMatch]:
    """Per-item metric row. ``None`` marks an ineligible metric, never a zero."""
    match = answer_correct(item, prediction)
    row: dict[str, float | None] = {
        "exact": float(match.exact),
        "tolerant": float(match.tolerant),
    }
    if item.answerable:
        row.update(retrieval_metrics(prediction.retrieved_ids, item.relevant_ids, ks))
        row.update(citation_metrics(prediction.cited_ids, item.relevant_ids))
    else:
        for name in retrieval_metrics([], {"x"}, ks):
            row[name] = None
        row.update({"citation_precision": None, "citation_recall": None})
    return row, match


def evaluate_arm(
    name: str,
    items: Sequence[BenchmarkItem],
    predictions: Mapping[str, BenchmarkPrediction],
    *,
    ks: Sequence[int] = DEFAULT_KS,
    seed: int = 7,
    samples: int = 1000,
) -> ArmResult:
    """Score one system arm over all items; a missing prediction counts as an abstention.

    Calibration (ECE, Brier, selective accuracy, AURC) is computed over answered items;
    abstentions are reported in ``abstention``.
    """
    unknown = set(predictions) - {item.id for item in items}
    if unknown:
        raise ValueError(f"Predictions for unknown items: {sorted(unknown)[:3]}")
    if len({item.id for item in items}) != len(items):
        raise ValueError("Duplicate item identity")
    rows: dict[str, dict[str, float | None]] = {}
    ordered: list[BenchmarkPrediction] = []
    confidences: list[float] = []
    correct: list[bool] = []
    diagnostics: Counter[str] = Counter()
    for item in items:
        prediction = predictions.get(item.id) or BenchmarkPrediction(
            item_id=item.id, abstained=True, confidence=0.0
        )
        ordered.append(prediction)
        row, match = evaluate_item(item, prediction, ks)
        rows[item.id] = row
        diagnostics.update(match.diagnostics)
        # Calibration covers answered items only; abstentions are scored by
        # abstention_metrics. An answer without a stated confidence claims certainty.
        if not prediction.abstained:
            confidences.append(1.0 if prediction.confidence is None else prediction.confidence)
            correct.append(match.exact)
    clusters = {item.id: item.cluster for item in items}
    summary = summarize_rows(
        [rows[item.id] for item in items],
        [item.cluster for item in items],
        seed=seed,
        samples=samples,
    )
    return ArmResult(
        name=name,
        rows=rows,
        clusters=clusters,
        summary=summary,
        calibration=calibration_metrics(confidences, correct),
        abstention=abstention_metrics(items, ordered),
        diagnostics=dict(sorted(diagnostics.items())),
        n_items=len(items),
    )


def compare_arms(
    baseline: ArmResult,
    other: ArmResult,
    metrics: Sequence[str] = ("exact", "mrr", "recall@3"),
    *,
    seed: int = 7,
    samples: int = 1000,
) -> dict[str, Any]:
    """Paired cluster-bootstrap difference ``other - baseline`` per metric."""
    out: dict[str, Any] = {}
    for metric in metrics:
        first = {k: v[metric] for k, v in baseline.rows.items() if v.get(metric) is not None}
        second = {k: v[metric] for k, v in other.rows.items() if v.get(metric) is not None}
        out[metric] = paired_cluster_difference(
            {k: float(v) for k, v in first.items() if v is not None},
            {k: float(v) for k, v in second.items() if v is not None},
            baseline.clusters,
            seed=seed,
            samples=samples,
        )
    return out


# ---------------------------------------------------------------------------- report

Arm = Callable[[BenchmarkQuery], BenchmarkPrediction]


def run_arms(
    items: Sequence[BenchmarkItem], arms: Mapping[str, Arm]
) -> dict[str, dict[str, BenchmarkPrediction]]:
    """Run each arm over every item's frozen, gold-stripped :class:`BenchmarkQuery`.

    Arms never receive the gold answer, program or gold evidence IDs.
    """
    queries = [item.query() for item in items]
    return {name: {query.id: arm(query) for query in queries} for name, arm in arms.items()}


def build_report(
    items: Sequence[BenchmarkItem],
    predictions: Mapping[str, Mapping[str, BenchmarkPrediction]],
    *,
    provenance: Provenance,
    title: str,
    baseline: str | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    seed: int = 7,
    samples: int = 1000,
) -> dict[str, Any]:
    """Leaderboard data: per-arm metrics with CIs and paired deltas against ``baseline``."""
    if not predictions:
        raise ValueError("At least one arm is required")
    results = {
        name: evaluate_arm(name, items, dict(preds), ks=ks, seed=seed, samples=samples)
        for name, preds in predictions.items()
    }
    base_name = baseline or next(iter(results))
    if base_name not in results:
        raise ValueError("Unknown baseline arm")
    splits = Counter(item.split for item in items)
    report: dict[str, Any] = {
        "title": title,
        "provenance": provenance,
        "n_items": len(items),
        "benchmarks": dict(sorted(Counter(item.benchmark for item in items).items())),
        "splits": dict(sorted(splits.items())),
        "clusters": len({item.cluster for item in items}),
        "baseline": base_name,
        "seed": seed,
        "bootstrap_samples": samples,
        "arms": {},
    }
    if "test" in splits:
        report["warning"] = (
            "Includes test-split items: report only; selecting or tuning an arm on them "
            "voids the held-out measurement."
        )
    for name, result in results.items():
        entry: dict[str, Any] = {
            "metrics": result.summary,
            "calibration": result.calibration,
            "abstention": result.abstention,
            "error_diagnostics": result.diagnostics,
        }
        if name != base_name:
            entry["delta_vs_baseline"] = compare_arms(
                results[base_name], result, seed=seed, samples=samples
            )
        report["arms"][name] = entry
    return report


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True)


def _cell(metric: Mapping[str, Any] | None) -> str:
    if not metric or metric.get("mean") is None:
        return "n/a"
    low, high = metric["ci95"]
    return f"{metric['mean']:.3f} [{low:.3f}, {high:.3f}]"


def _delta(entry: Mapping[str, Any] | None) -> str:
    if not entry or entry.get("delta") is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{entry['delta']:+.3f} [{low:+.3f}, {high:+.3f}]"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Leaderboard in Markdown. The first line states what kind of result it is."""
    labels = {
        "fixture": "FIXTURE (synthetic golden data; a regression check, not a measurement)",
        "measured": "MEASURED (run by this repository on the stated split)",
        "reported": "REPORTED (copied from an external source; not reproduced here)",
    }
    arms: Mapping[str, Mapping[str, Any]] = report["arms"]
    lines = [
        f"# {report['title']}",
        "",
        f"Provenance: **{labels[report['provenance']]}**",
        f"Items: {report['n_items']} in {report['clusters']} clusters; splits "
        f"{report['splits']}; benchmarks {report['benchmarks']}",
        f"Intervals: 95% cluster bootstrap, {report['bootstrap_samples']} resamples, "
        f"seed {report['seed']}. Baseline arm: `{report['baseline']}`.",
    ]
    if "warning" in report:
        lines += ["", f"> Warning: {report['warning']}"]
    columns = ("exact", "tolerant", "recall@3", "mrr", "ndcg@5", "citation_precision")
    lines += ["", "## Leaderboard", "", "| arm | " + " | ".join(columns) + " |"]
    lines.append("|---|" + "---|" * len(columns))
    for name, entry in arms.items():
        cells = [_cell(entry["metrics"].get(column)) for column in columns]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += ["", "## Paired difference vs baseline (arm minus baseline)", ""]
    lines += ["| arm | exact | mrr | recall@3 |", "|---|---|---|---|"]
    for name, entry in arms.items():
        if "delta_vs_baseline" in entry:
            delta = entry["delta_vs_baseline"]
            lines.append(
                f"| `{name}` | {_delta(delta['exact'])} | {_delta(delta['mrr'])} | "
                f"{_delta(delta['recall@3'])} |"
            )
    lines += ["", "## Abstention and calibration (calibration over answered items only)", ""]
    lines += [
        "| arm | ECE | Brier | AURC | selective acc @0.5 | @0.8 | abstain (answerable) "
        "| abstain (unanswerable) | abstention precision | abstention recall |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in arms.items():
        cal, absn = entry["calibration"], entry["abstention"]
        selective = cal.get("selective", {})

        def fmt(value: Any) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        lines.append(
            f"| `{name}` | {fmt(cal.get('ece'))} | {fmt(cal.get('brier'))} | "
            f"{fmt(cal.get('aurc'))} | {fmt(selective.get('0.50'))} | "
            f"{fmt(selective.get('0.80'))} | {fmt(absn.get('abstain_rate_answerable'))} | "
            f"{fmt(absn.get('abstain_rate_unanswerable'))} | "
            f"{fmt(absn.get('abstention_precision'))} | {fmt(absn.get('abstention_recall'))} |"
        )
    lines += ["", "## Numeric error classes (counts of mismatched answers)", ""]
    for name, entry in arms.items():
        counts = entry["error_diagnostics"]
        rendered = ", ".join(f"{key}: {value}" for key, value in counts.items()) or "none"
        lines.append(f"- `{name}`: {rendered}")
    return "\n".join(lines) + "\n"


def mean_of(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
