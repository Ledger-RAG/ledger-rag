"""Deterministic golden fixture runner: retrieval and reasoning ablations with zero GPU.

The fixture (``tests/fixtures/golden_financial_qa.json``) holds synthetic, filing-style
documents of fictional companies, gold answers and a few pre-recorded reader samples per
question. Nothing here calls a model or a network: retrieval is the repository's
:class:`MemoryRetriever` (lexical BM25), optionally followed by the table boost, and the
"reader" replays the recorded samples. The samples are deliberately seeded with the unit and
period slips the verifier targets (later-period denominators, percent/fraction slips,
thousands read as millions), so the ablation checks that each stage is wired and scored
end to end. It is a regression fixture: a result here is labelled ``fixture`` and says
nothing about real-world accuracy.

Arms (each adds one stage to the previous):

- ``greedy_bm25``: first recorded sample, lexical retrieval.
- ``vote_bm25``: execute every sample and majority-vote on the executed value.
- ``vote_verified_bm25``: demote samples with unit errors before voting.
- ``vote_verified_boost``: additionally rerank retrieval with the table boost.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ledger_rag.core.models import Chunk, Document, Hit, Principal, QueryRequest
from ledger_rag.evaluation.benchmarks.suite import (
    BenchmarkItem,
    BenchmarkPrediction,
    Provenance,
    build_report,
)
from ledger_rag.evaluation.official.finqa import execute
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.reasoning.consistency import Candidate, decide
from ledger_rag.reasoning.dsl import ProgramParseError
from ledger_rag.reasoning.expression import compile_expression
from ledger_rag.reasoning.verifier import Fact, facts_from_table, guard_candidates
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.table_boost import TableBoost

ARMS = ("greedy_bm25", "vote_bm25", "vote_verified_bm25", "vote_verified_boost")
POOL = 10  # candidates retrieved before the boost; also the depth scored for retrieval
ANSWER_DEPTH = 3  # chunks a reader may use to build verification facts


@dataclass(frozen=True)
class GoldenFixture:
    tenant: str
    documents: tuple[Document, ...]
    items: tuple[BenchmarkItem, ...]
    samples: Mapping[str, tuple[Mapping[str, str | None], ...]]


def load_golden(path: Path) -> GoldenFixture:
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    tenant = str(raw["tenant"])
    documents = tuple(
        Document(
            id=doc["id"],
            tenant_id=tenant,
            title=doc["title"],
            text=doc["text"],
            source=f"urn:golden:{doc['id']}",
            published_at=date.fromisoformat(doc["published_at"]),
            metadata={"company": doc["company"], "fiscal_year": doc["fiscal_year"]},
        )
        for doc in raw["documents"]
    )
    items: list[BenchmarkItem] = []
    samples: dict[str, tuple[Mapping[str, str | None], ...]] = {}
    for record in raw["items"]:
        samples[record["id"]] = tuple(record["samples"])
        items.append(
            BenchmarkItem(
                id=record["id"],
                benchmark="golden",
                split="dev",
                question=record["question"],
                gold_answer=record["gold_answer"],
                answer_type=record["answer_type"],
                scale=record.get("scale"),
                gold_doc_ids=record["gold_doc_ids"],
                answerable=record.get("answerable", True),
                program=record.get("program"),
                cluster=record["cluster"],
            )
        )
    return GoldenFixture(tenant, documents, tuple(items), samples)


def table_rows(text: str) -> list[list[str]]:
    """Rows of the first pipe table in ``text`` (separator row dropped)."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or set(stripped) <= set("|-: "):
            continue
        rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    return rows


def facts_from_hits(hits: list[Hit]) -> list[Fact]:
    """Verification facts a reader could read from retrieved chunks (their own tables)."""
    facts: list[Fact] = []
    for hit in hits:
        rows = table_rows(hit.chunk.text)
        if rows:
            facts.extend(facts_from_table(rows, hit.chunk.title))
    return facts


async def index(fixture: GoldenFixture) -> MemoryRetriever:
    store = MemoryRetriever()
    chunks: list[Chunk] = []
    for document in fixture.documents:
        chunks.extend(chunk_document(document))
    await store.upsert(chunks)
    return store


def _documents(hits: list[Hit]) -> list[str]:
    return list(dict.fromkeys(hit.chunk.document_id for hit in hits))


def _vote(
    item: BenchmarkItem,
    samples: tuple[Mapping[str, str | None], ...],
    facts: list[Fact] | None,
) -> tuple[str, bool, float]:
    """Answer, abstained flag and agreement of the (optionally verified) majority vote."""
    candidates: list[Candidate] = []
    # The first recorded sample with a program supplies that program's stated answer, for
    # both verification and the final prediction, so the pair never disagrees.
    answers: dict[str, str] = {}
    for sample in samples:
        expression = sample.get("program")
        if not expression:
            candidates.append(Candidate(None, None, "no_program"))
            continue
        try:
            value = execute(compile_expression(expression).text, []).value
        except ProgramParseError:
            # An unparseable or unexecutable recorded sample is an invalid candidate.
            candidates.append(Candidate(expression, None, "unparseable"))
            continue
        candidates.append(Candidate(expression, value))
        answers.setdefault(expression, str(sample.get("answer") or ""))
    if facts is not None:
        candidates = guard_candidates(
            candidates,
            facts=facts,
            question=item.question,
            answer=lambda candidate: answers.get(candidate.program or "") or None,
        )
    decision = decide(candidates)
    if decision.program is None:
        return "", True, 0.0
    return answers.get(decision.program, ""), False, decision.agreement


async def run_golden(
    fixture: GoldenFixture, *, boost: TableBoost | None = None
) -> dict[str, dict[str, BenchmarkPrediction]]:
    """Predictions of every arm over every item."""
    store = await index(fixture)
    principal = Principal(subject="golden", tenant_id=fixture.tenant)
    ranker = boost or TableBoost()
    out: dict[str, dict[str, BenchmarkPrediction]] = {arm: {} for arm in ARMS}
    for item in fixture.items:
        query = QueryRequest(question=item.question, top_k=POOL)
        pool = await store.search(query, principal)
        boosted = ranker.rerank(item.question, pool)
        samples = fixture.samples[item.id]
        first = samples[0]
        for arm in ARMS:
            hits = boosted if arm.endswith("boost") else pool
            retrieved = _documents(hits)
            facts = facts_from_hits(hits[:ANSWER_DEPTH]) if "verified" in arm else None
            if arm == "greedy_bm25":
                abstained = not first.get("program")
                answer, confidence = ("" if abstained else str(first.get("answer") or "")), 0.5
            else:
                answer, abstained, confidence = _vote(item, samples, facts)
            out[arm][item.id] = BenchmarkPrediction(
                item_id=item.id,
                answer=answer,
                abstained=abstained,
                confidence=confidence if not abstained else None,
                cited_ids=retrieved[:1],
                retrieved_ids=retrieved,
            )
    return out


async def golden_report(
    fixture: GoldenFixture, *, samples: int = 500, seed: int = 7
) -> dict[str, Any]:
    predictions = await run_golden(fixture)
    provenance: Provenance = "fixture"
    return build_report(
        fixture.items,
        predictions,
        provenance=provenance,
        title="Golden financial QA ablation (synthetic fixture)",
        baseline=ARMS[0],
        samples=samples,
        seed=seed,
    )
