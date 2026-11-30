"""Incremental builds and the retrieval-quality promotion gate.

**Incremental diff.** A build is a full, immutable collection, but re-embedding
unchanged documents is wasted GPU spend. ``diff_documents`` compares the documents of a
new build with the base build's stored chunks, document by document:

- ``added``: no chunks in the base; ``deleted``: base documents the new build omits
  (they are simply not written, so they vanish from the new collection);
- ``modified``: content version (title, text, source, publication date) or chunk ids
  differ; every chunk is re-embedded;
- ``unchanged``: same content version and the same chunk ids; the stored dense vectors
  are copied and nothing is embedded. Payloads (including ACLs) are always rewritten
  from the current documents, so an ACL-only change reaches the new build even though
  its vectors are reused (``acl_changed``).

**Promotion gate.** ``evaluate_golden`` runs a golden set against a candidate build
through its real retriever (so Qdrant filters are exercised) and reports Recall@k,
MRR and NDCG@k at document level plus isolation invariants checked independently of
the retriever: no cross-tenant hit, no hit outside the principal's groups, no hit
published after ``as_of``, no forbidden document, no hits for ``expect_empty`` cases.
``check_gate`` fails on any violation, any metric under its floor and any metric that
dropped more than ``max_regression`` against the serving build. Reports hold ids and
numbers only, never document text or questions.
"""

import asyncio
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ledger_rag.core.contracts import Retriever
from ledger_rag.core.models import Document, Hit, Principal, QueryRequest
from ledger_rag.corpus.index import GATE_FAILED, IndexRegistry, PromotionError
from ledger_rag.corpus.spec import CorpusSpec, GateSpec
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.ingestion.context import document_hash

log = structlog.get_logger(__name__)
CONCURRENCY = 4
MAX_TOP_K = 10  # QueryRequest.top_k ceiling; metrics use the same k
METRICS = ("ndcg", "mrr", "recall")


# --- incremental diff ----------------------------------------------------------------


@dataclass(frozen=True)
class Diff:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: tuple[str, ...]
    acl_changed: tuple[str, ...] = ()
    reusable_chunks: frozenset[str] = field(default_factory=frozenset)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.modified or self.deleted or self.acl_changed)

    def summary(self) -> dict[str, Any]:
        return {
            "added": list(self.added),
            "modified": list(self.modified),
            "deleted": list(self.deleted),
            "unchanged": len(self.unchanged),
            "acl_changed": list(self.acl_changed),
            "reusable_chunks": len(self.reusable_chunks),
        }


def diff_documents(
    documents: Iterable[Document],
    base: Mapping[str, Mapping[str, str]],
    *,
    base_acl: Mapping[str, Sequence[str]] | None = None,
    profile: str = "v1",
    summaries: Mapping[str, str] | None = None,
) -> Diff:
    """Classify ``documents`` against ``base`` (``Retriever.chunk_index`` output).

    ``base_acl`` maps document ids to the groups stored on the base build; documents
    absent from it are not compared for ACL changes.
    """
    added: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []
    acl_changed: list[str] = []
    reusable: set[str] = set()
    seen: set[str] = set()
    for document in documents:
        seen.add(document.id)
        stored = base.get(document.id)
        if not stored:
            added.append(document.id)
            continue
        summary = None
        if profile == "v3":
            summary = (summaries or {}).get(document_hash(document.title, document.text))
        try:
            chunks = chunk_document(document, profile=profile, summary=summary)  # type: ignore[arg-type]
        except ValueError:
            modified.append(document.id)
            continue
        same = {chunk.id for chunk in chunks} == set(stored) and set(stored.values()) == {
            document.content_version
        }
        if not same:
            modified.append(document.id)
            continue
        unchanged.append(document.id)
        reusable.update(stored)
        if base_acl is not None and document.id in base_acl:
            if sorted(base_acl[document.id]) != sorted(document.allowed_groups):
                acl_changed.append(document.id)
    deleted = sorted(set(base) - seen)
    return Diff(
        tuple(added),
        tuple(modified),
        tuple(deleted),
        tuple(unchanged),
        tuple(acl_changed),
        frozenset(reusable),
    )


# --- golden set ----------------------------------------------------------------------


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    tenant_id: str = Field(min_length=1, max_length=200)
    groups: list[str] = Field(default_factory=list, max_length=100)
    as_of: date | None = None
    relevant: list[str] = Field(default_factory=list, max_length=50)
    forbidden: list[str] = Field(default_factory=list, max_length=50)
    expect_empty: bool = False

    @model_validator(mode="after")
    def has_expectation(self) -> "GoldenCase":
        if self.expect_empty and self.relevant:
            raise ValueError("A case cannot both expect hits and expect none")
        if not (self.relevant or self.forbidden or self.expect_empty):
            raise ValueError("A case needs relevant, forbidden or expect_empty")
        return self

    @property
    def principal(self) -> Principal:
        return Principal(subject=f"golden:{self.id}", tenant_id=self.tenant_id, groups=self.groups)


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    cases: list[GoldenCase] = Field(min_length=1, max_length=5000)

    @model_validator(mode="after")
    def valid(self) -> "GoldenSet":
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Golden case ids must be unique")
        if not any(case.relevant for case in self.cases):
            raise ValueError("A golden set needs at least one case with relevant documents")
        return self


def load_golden(path: Path) -> tuple[GoldenSet, str]:
    """The golden set and the SHA-256 of its bytes (recorded in the gate report)."""
    data = path.read_bytes()
    try:
        return GoldenSet.model_validate(json.loads(data)), hashlib.sha256(data).hexdigest()
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"Invalid golden set {path.name}: {type(exc).__name__}") from None


# --- metrics -------------------------------------------------------------------------


def ranked_documents(hits: Sequence[Hit]) -> list[str]:
    """Distinct document ids in rank order (a document's best chunk sets its rank)."""
    return list(dict.fromkeys(hit.chunk.document_id for hit in hits))


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    wanted = set(relevant)
    return len(wanted & set(ranked[:k])) / len(wanted)


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    wanted = set(relevant)
    for position, document in enumerate(ranked[:k], 1):
        if document in wanted:
            return 1 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    wanted = set(relevant)
    gain = sum(1 / math.log2(i + 2) for i, doc in enumerate(ranked[:k]) if doc in wanted)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(wanted), k)))
    return gain / ideal


def isolation_violations(case: GoldenCase, hits: Sequence[Hit]) -> list[str]:
    """Reason codes for hits that break tenant, ACL or ``as_of`` isolation."""
    codes: set[str] = set()
    groups = set(case.groups)
    for hit in hits:
        chunk = hit.chunk
        if chunk.tenant_id != case.tenant_id:
            codes.add("tenant_leak")
        if chunk.allowed_groups and not groups & set(chunk.allowed_groups):
            codes.add("acl_leak")
        if case.as_of is not None and chunk.published_at > case.as_of:
            codes.add("as_of_leak")
        if chunk.document_id in case.forbidden:
            codes.add("forbidden_document")
    if case.expect_empty and hits:
        codes.add("unexpected_hits")
    return sorted(codes)


@dataclass
class GoldenResult:
    metrics: dict[str, float]
    cases: int
    scored: int
    isolation_cases: int
    violations: list[dict[str, str]]


async def evaluate_golden(retriever: Retriever, golden: GoldenSet, k: int) -> GoldenResult:
    """Run every case through ``retriever``; retrieval errors propagate (no silent skip)."""
    if not 1 <= k <= MAX_TOP_K:
        raise ValueError(f"k must be between 1 and {MAX_TOP_K}")
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def run(case: GoldenCase) -> list[Hit]:
        request = QueryRequest(question=case.question, as_of=case.as_of, top_k=k)
        async with semaphore:
            return await retriever.search(request, case.principal)

    all_hits = await asyncio.gather(*(run(case) for case in golden.cases))
    totals = {name: 0.0 for name in METRICS}
    scored = 0
    violations: list[dict[str, str]] = []
    for case, hits in zip(golden.cases, all_hits, strict=True):
        for code in isolation_violations(case, hits):
            violations.append({"case": case.id, "code": code})
        if case.relevant:
            ranked = ranked_documents(hits)
            totals["ndcg"] += ndcg_at_k(ranked, case.relevant, k)
            totals["mrr"] += reciprocal_rank(ranked, case.relevant, k)
            totals["recall"] += recall_at_k(ranked, case.relevant, k)
            scored += 1
    metrics = {name: round(total / scored, 6) for name, total in totals.items()}
    isolation = sum(1 for case in golden.cases if case.forbidden or case.expect_empty)
    return GoldenResult(metrics, len(golden.cases), scored, isolation, violations)


# --- gate ------------------------------------------------------------------------------


@dataclass
class GateReport:
    passed: bool
    k: int
    golden_sha256: str
    cases: int
    scored: int
    isolation_cases: int
    metrics: dict[str, float]
    baseline: dict[str, float] | None
    violations: list[dict[str, str]]

    def summary(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "k": self.k,
            "golden_sha256": self.golden_sha256,
            "cases": self.cases,
            "scored": self.scored,
            "isolation_cases": self.isolation_cases,
            "metrics": self.metrics,
            "baseline": self.baseline,
            "violations": self.violations[:50],
        }


def check_gate(
    gate: GateSpec,
    candidate: GoldenResult,
    baseline: GoldenResult | None,
    *,
    golden_sha256: str,
) -> GateReport:
    violations = list(candidate.violations)
    floors = {"ndcg": gate.min_ndcg, "mrr": gate.min_mrr, "recall": gate.min_recall}
    for name, floor in floors.items():
        if candidate.metrics[name] < floor:
            violations.append({"case": "*", "code": f"below_min_{name}"})
    if baseline is not None:
        for name in METRICS:
            if baseline.metrics[name] - candidate.metrics[name] > gate.max_regression + 1e-9:
                violations.append({"case": "*", "code": f"regression_{name}"})
    return GateReport(
        passed=not violations,
        k=gate.k,
        golden_sha256=golden_sha256,
        cases=candidate.cases,
        scored=candidate.scored,
        isolation_cases=candidate.isolation_cases,
        metrics=candidate.metrics,
        baseline=baseline.metrics if baseline else None,
        violations=violations,
    )


async def run_gate(
    gate: GateSpec,
    golden: GoldenSet,
    candidate: Retriever,
    baseline: Retriever | None,
    *,
    golden_sha256: str,
) -> GateReport:
    result = await evaluate_golden(candidate, golden, gate.k)
    previous = await evaluate_golden(baseline, golden, gate.k) if baseline else None
    return check_gate(gate, result, previous, golden_sha256=golden_sha256)


class GateRejected(PromotionError):
    """The candidate failed the quality gate; ``report`` lists why (ids and numbers only)."""

    def __init__(self, collection: str, report: GateReport) -> None:
        codes = sorted({v["code"] for v in report.violations})
        super().__init__(f"{collection!r} failed the promotion gate: {', '.join(codes)}")
        self.report = report


async def promote_gated(
    registry: IndexRegistry,
    spec: CorpusSpec,
    collection: str,
    *,
    golden: GoldenSet,
    golden_sha256: str,
    candidate: Retriever,
    baseline: Retriever | None,
    adopt: bool = False,
) -> tuple[str | None, GateReport]:
    """Run the gate and move the alias only if it passes; returns ``(previous, report)``.

    A failing candidate is marked ``gate_failed`` with its report, which makes it
    unpromotable (and ineligible as a rollback target) until a later run passes.
    """
    if spec.gate is None:
        raise PromotionError(f"{spec.id!r} defines no [gate]; nothing to enforce")
    report = await run_gate(spec.gate, golden, candidate, baseline, golden_sha256=golden_sha256)
    record = await registry.record(collection)
    if record is not None:
        failed_before = record.get("status") == GATE_FAILED
        await registry.annotate(
            collection,
            gate=report.summary(),
            **({} if report.passed else {"status": GATE_FAILED}),
            **({"status": "verified"} if report.passed and failed_before else {}),
        )
    log.info(
        "corpus.gate",
        corpus=spec.id,
        collection=collection,
        passed=report.passed,
        violations=len(report.violations),
    )
    if not report.passed:
        raise GateRejected(collection, report)
    previous = await registry.promote(spec.index.alias, collection, adopt=adopt)
    return previous, report
