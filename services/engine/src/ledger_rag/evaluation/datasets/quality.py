"""Dataset integrity and leakage audit, plus a document-level SEC filing adapter.

``audit`` checks one normalized dataset (``documents.jsonl`` + ``questions.jsonl``
from :mod:`ledger_rag.evaluation.datasets.build`) for:

* identity: duplicate item ids and duplicate ``(tenant, document)`` ids;
* evidence: gold documents/units that do not exist, items without unit-level
  evidence, table-backed questions whose document has no table;
* answers: empty answers, numeric answers that do not parse to one finite number,
  yes/no answers outside ``yes``/``no``, multi-span answers with fewer than two spans;
* leakage across splits: the same question (exact, then normalized) over the same
  gold evidence in two splits, gold documents shared across splits, and different
  document ids with identical normalized text cited from different splits;
* access metadata: tenant/ACL/publication-date completeness, cross-tenant gold
  evidence, future or placeholder publication dates, publication before the end of
  the fiscal year it reports, and eval-only (license) data in a training split.

``cross_dataset_overlap`` compares the evidence of one dataset's training items with
another's evaluation items (for example ConvFinQA dev pages inside FinQA train).

Reports carry ids, counts and SHA-256 digests only: never question, answer or
document text. Normalization is NFKC + casefold + punctuation/whitespace collapse;
it does not detect paraphrases, so a passing audit is not proof of zero leakage.

The filing adapter maps already-extracted SEC filings (``SecFiling``) and DocFinQA
style rows (one full filing ``Context`` per question) onto the existing
``CorpusDocument``/``QAItem`` contracts. It downloads nothing: callers stream
records from local files (``iter_jsonl``), so unit tests use tiny fixtures.
``published_at`` is the filing date when known (``as_of`` is a publication date,
never a fiscal year); unknown dates use ``UNKNOWN_DATE``, which ``audit`` flags.
"""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ledger_rag.evaluation.datasets import convfinqa
from ledger_rag.evaluation.datasets.financebench import answer_type
from ledger_rag.evaluation.datasets.schema import (
    AnswerType,
    CorpusDocument,
    QAItem,
    Unit,
    Usage,
    format_number,
    read_jsonl,
    render_table,
    table_rows,
    unit_id,
)
from ledger_rag.evaluation.datasets.sources import SOURCES

AUDIT_VERSION = 1
UNKNOWN_DATE = date(1970, 1, 1)
NORMALIZATION = (
    "NFKC, casefold, thousands separators removed, punctuation stripped, whitespace collapsed; "
    "not paraphrase detection"
)
Severity = Literal["fail", "warn", "info"]
MAX_EXAMPLES = 10
# Datasets whose every document is a table-bearing report page or context.
TABLE_DATASETS = frozenset({"finqa", "tatqa", "convfinqa"})
EVAL_SPLITS = frozenset({"dev", "test", "validation", "open_source"})
_NUMERIC = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalize_text(text: str) -> str:
    """Comparison form for leakage checks (see ``NORMALIZATION``)."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    folded = re.sub(r"[^\w%.$]+", " ", folded)
    return " ".join(folded.split()).strip(" .")


def parse_numeric_answer(answer: str) -> float | None:
    """One finite number from a gold answer (``$1,234.5``, ``(12)``, ``12.5%``), else None."""
    text = unicodedata.normalize("NFKC", answer).strip()
    text = text.replace("−", "-").replace("–", "-").replace(",", "")
    text = re.sub(r"[$€£¥%]|\b(?:usd|percent)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"([-+(])\s+", r"\1", text).strip()
    negative = bool(re.fullmatch(r"\(\s*[^()]+\s*\)", text))
    text = text.strip("()").strip()
    if not _NUMERIC.fullmatch(text):
        return None
    value = float(text)
    if not math.isfinite(value):
        return None
    return -abs(value) if negative else value


class _Check:
    def __init__(self, name: str, severity: Severity, description: str) -> None:
        self.name = name
        self.severity = severity
        self.description = description
        self.count = 0
        self.examples: list[str] = []

    def hit(self, example: str) -> None:
        self.count += 1
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append(example)

    def report(self) -> dict[str, Any]:
        return {
            "status": "pass" if not self.count else self.severity,
            "severity": self.severity,
            "count": self.count,
            "description": self.description,
            "examples": self.examples,
        }


_CHECKS: tuple[tuple[str, Severity, str], ...] = (
    ("duplicate_item_ids", "fail", "QA item ids appear more than once"),
    ("duplicate_document_ids", "fail", "(tenant, document id) appears more than once"),
    ("missing_gold_documents", "fail", "items cite gold documents absent from the corpus"),
    ("missing_gold_units", "fail", "items cite gold units absent from their documents"),
    ("items_without_unit_evidence", "warn", "items with document-level gold only"),
    ("missing_tables", "fail", "table-backed items or table datasets without a table unit"),
    ("empty_answers", "fail", "items with an empty gold answer"),
    ("malformed_numeric_answers", "fail", "number/percent answers that are not one number"),
    ("malformed_yes_no_answers", "fail", "yes_no answers other than yes/no"),
    ("multi_span_shape", "warn", "multi_span answers with fewer than two spans"),
    ("malformed_turn_history", "fail", "turn history that does not alternate user/assistant"),
    ("cross_split_exact_question", "fail", "identical question and gold evidence in two splits"),
    (
        "cross_split_normalized_question",
        "fail",
        "normalized-equal question and gold evidence in two splits (exact matches excluded)",
    ),
    (
        "cross_split_question_text",
        "info",
        "normalized question text in two splits over different evidence (often templates)",
    ),
    ("within_split_duplicate_questions", "warn", "same question and evidence twice in a split"),
    ("cross_split_documents", "warn", "gold documents cited by items in more than one split"),
    (
        "cross_split_document_content",
        "warn",
        "different document ids with identical normalized text cited from different splits",
    ),
    ("cross_tenant_gold", "fail", "one item's gold documents span several tenants"),
    ("eval_only_in_train", "fail", "eval_only (license) items in a training split"),
    ("unknown_publication_date", "warn", "documents with the placeholder publication date"),
    ("future_publication_date", "fail", "documents published after the audit date"),
    (
        "publication_before_fiscal_year",
        "warn",
        "publication date earlier than the fiscal year the document reports",
    ),
    ("public_within_tenant", "info", "documents with no group ACL (visible tenant-wide)"),
    ("missing_company", "info", "documents without a company attribution"),
)


def _question_key(item: QAItem, *, normalized: bool) -> str:
    question = normalize_text(item.question) if normalized else item.question
    history = [normalize_text(t.content) if normalized else t.content for t in item.turns]
    return sha256_text(json.dumps([history, question, sorted(item.gold_document_ids)]))


def audit(
    documents: Sequence[CorpusDocument],
    items: Sequence[QAItem],
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Integrity, leakage and metadata report; ``passed`` is False on any failing check."""
    checks = {name: _Check(name, severity, text) for name, severity, text in _CHECKS}
    today = today or datetime.now(UTC).date()

    by_id: dict[str, list[CorpusDocument]] = defaultdict(list)
    for document in documents:
        by_id[document.id].append(document)
    for (tenant, document_id), count in Counter((d.tenant_id, d.id) for d in documents).items():
        if count > 1:
            checks["duplicate_document_ids"].hit(f"{tenant}:{document_id}")
    for item_id, count in Counter(item.id for item in items).items():
        if count > 1:
            checks["duplicate_item_ids"].hit(item_id)

    for document in documents:
        if document.published_at == UNKNOWN_DATE:
            checks["unknown_publication_date"].hit(document.id)
        elif document.published_at > today:
            checks["future_publication_date"].hit(document.id)
        if (
            document.fiscal_year is not None
            and document.published_at != UNKNOWN_DATE
            and document.published_at.year < document.fiscal_year
        ):
            checks["publication_before_fiscal_year"].hit(document.id)
        if not document.allowed_groups:
            checks["public_within_tenant"].hit(document.id)
        if not document.company:
            checks["missing_company"].hit(document.id)
        if document.dataset in TABLE_DATASETS and not any(
            unit.kind == "table" for unit in document.units
        ):
            checks["missing_tables"].hit(document.id)

    for item in items:
        _audit_item(item, by_id, checks)
    _audit_leakage(documents, items, checks)

    reports = {name: check.report() for name, check in checks.items()}
    failures = [name for name, report in reports.items() if report["status"] == "fail"]
    return {
        "audit_version": AUDIT_VERSION,
        "audited_on": today.isoformat(),
        "datasets": sorted({item.dataset for item in items} | {d.dataset for d in documents}),
        "documents": len(documents),
        "items": len(items),
        "splits": dict(sorted(Counter(item.split for item in items).items())),
        "tenants": sorted({d.tenant_id for d in documents}),
        "normalization": NORMALIZATION,
        "checks": reports,
        "failures": failures,
        "warnings": [name for name, report in reports.items() if report["status"] == "warn"],
        "passed": not failures,
        "privacy": "Ids, counts and SHA-256 digests only; no question, answer or document text.",
    }


def _audit_item(
    item: QAItem, by_id: Mapping[str, list[CorpusDocument]], checks: dict[str, _Check]
) -> None:
    gold = [document for key in item.gold_document_ids for document in by_id.get(key, [])]
    if any(key not in by_id for key in item.gold_document_ids):
        checks["missing_gold_documents"].hit(item.id)
    if len({document.tenant_id for document in gold}) > 1:
        checks["cross_tenant_gold"].hit(item.id)
    units = {unit.unit_id: unit for document in gold for unit in document.units}
    # Connectors that drop unresolvable gold keys (FinQA) record how many they dropped.
    dropped = item.metadata.get("unknown_gold_units")
    if any(key not in units for key in item.gold_unit_ids) or (
        isinstance(dropped, int) and dropped > 0
    ):
        checks["missing_gold_units"].hit(item.id)
    if not item.gold_unit_ids:
        checks["items_without_unit_evidence"].hit(item.id)
    answer_from = item.metadata.get("answer_from")
    table_backed = (isinstance(answer_from, str) and "table" in answer_from) or any(
        key.rpartition("#")[2].startswith("table") for key in item.gold_unit_ids
    )
    if table_backed and gold and not any(unit.kind == "table" for unit in units.values()):
        checks["missing_tables"].hit(item.id)
    if not item.answer.strip():
        checks["empty_answers"].hit(item.id)
    elif item.answer_type in {"number", "percent"} and parse_numeric_answer(item.answer) is None:
        checks["malformed_numeric_answers"].hit(item.id)
    elif item.answer_type == "yes_no" and normalize_text(item.answer) not in {"yes", "no"}:
        checks["malformed_yes_no_answers"].hit(item.id)
    if item.answer_type == "multi_span" and len(item.answers) < 2:
        checks["multi_span_shape"].hit(item.id)
    roles = [turn.role for turn in item.turns]
    if roles != ["user", "assistant"] * (len(roles) // 2) or len(roles) % 2:
        checks["malformed_turn_history"].hit(item.id)
    if item.usage == "eval_only" and item.split not in EVAL_SPLITS:
        checks["eval_only_in_train"].hit(item.id)


def _audit_leakage(
    documents: Sequence[CorpusDocument],
    items: Sequence[QAItem],
    checks: dict[str, _Check],
) -> None:
    exact: dict[str, list[QAItem]] = defaultdict(list)
    normalized: dict[str, list[QAItem]] = defaultdict(list)
    text_only: dict[str, list[QAItem]] = defaultdict(list)
    for item in items:
        exact[_question_key(item, normalized=False)].append(item)
        normalized[_question_key(item, normalized=True)].append(item)
        text_only[sha256_text(normalize_text(item.question))].append(item)
    exact_cross: set[str] = set()
    for group in exact.values():
        if len({item.split for item in group}) > 1:
            exact_cross.update(item.id for item in group)
            checks["cross_split_exact_question"].hit(",".join(sorted(i.id for i in group)[:4]))
    normalized_cross: set[str] = set()
    for group in normalized.values():
        splits = Counter(item.split for item in group)
        if len(splits) > 1:
            normalized_cross.update(item.id for item in group)
            if not {item.id for item in group} <= exact_cross:
                checks["cross_split_normalized_question"].hit(
                    ",".join(sorted(i.id for i in group)[:4])
                )
        if any(count > 1 for count in splits.values()):
            checks["within_split_duplicate_questions"].hit(
                ",".join(sorted(i.id for i in group)[:4])
            )
    for digest, group in text_only.items():
        if (
            len({item.split for item in group}) > 1
            and not {item.id for item in group} <= normalized_cross
        ):
            checks["cross_split_question_text"].hit(digest[:16])

    document_splits: dict[str, set[str]] = defaultdict(set)
    for item in items:
        for key in item.gold_document_ids:
            document_splits[key].add(item.split)
    for key, cited_from in sorted(document_splits.items()):
        if len(cited_from) > 1:
            checks["cross_split_documents"].hit(key)
    content: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        if document.id in document_splits:
            content[sha256_text(normalize_text(document.text))].add(document.id)
    for digest, identifiers in sorted(content.items()):
        spanned: set[str] = set().union(*(document_splits[key] for key in identifiers))
        if len(identifiers) > 1 and len(spanned) > 1:
            checks["cross_split_document_content"].hit(digest[:16])


def cross_dataset_overlap(
    reference_documents: Sequence[CorpusDocument],
    reference_items: Sequence[QAItem],
    candidate_documents: Sequence[CorpusDocument],
    candidate_items: Sequence[QAItem],
    *,
    reference_splits: Iterable[str] = ("train",),
    candidate_splits: Iterable[str] = ("dev", "test", "open_source"),
) -> dict[str, Any]:
    """Evaluation evidence/questions of ``candidate`` already present in ``reference`` training.

    Compares normalized document text digests (ids differ across datasets) and
    normalized question digests. Overlap is a contamination risk, not proof of it.
    """
    reference_split_set, candidate_split_set = set(reference_splits), set(candidate_splits)

    def evidence(
        documents: Sequence[CorpusDocument], items: Sequence[QAItem], splits: set[str]
    ) -> tuple[dict[str, str], set[str]]:
        cited = {key for item in items if item.split in splits for key in item.gold_document_ids}
        digests = {
            sha256_text(normalize_text(document.text)): document.id
            for document in documents
            if document.id in cited
        }
        questions = {
            sha256_text(normalize_text(item.question)) for item in items if item.split in splits
        }
        return digests, questions

    reference_docs, reference_questions = evidence(
        reference_documents, reference_items, reference_split_set
    )
    candidate_docs, candidate_questions = evidence(
        candidate_documents, candidate_items, candidate_split_set
    )
    shared = sorted(candidate_docs[digest] for digest in set(candidate_docs) & set(reference_docs))
    return {
        "reference_splits": sorted(reference_split_set),
        "candidate_splits": sorted(candidate_split_set),
        "candidate_evidence_documents": len(candidate_docs),
        "shared_evidence_documents": len(shared),
        "shared_evidence_examples": shared[:MAX_EXAMPLES],
        "shared_normalized_questions": len(candidate_questions & reference_questions),
        "normalization": NORMALIZATION,
    }


def load_normalized(directory: Path) -> tuple[list[CorpusDocument], list[QAItem]]:
    return (
        read_jsonl(directory / "documents.jsonl", CorpusDocument),
        read_jsonl(directory / "questions.jsonl", QAItem),
    )


# --- FinQA connector -----------------------------------------------------------------

FINQA_SPLITS = ("train", "dev", "test")


def _finqa_answer(value: Any) -> tuple[str, AnswerType]:
    if isinstance(value, str):
        normalized = value.strip().lower()
        return normalized, "yes_no" if normalized in {"yes", "no"} else "text"
    return format_number(value), "number"


def finqa_build(
    raw: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[list[CorpusDocument], list[QAItem]]:
    """FinQA raw splits (``train.json`` ...) as ``CorpusDocument``/``QAItem`` records.

    Pages reuse the ConvFinQA page mapping (itself FinQA's ``page_document``), so ids,
    tenant, ACL and dates match the ``finqa_gte_modernbert_v1`` collection. The gold
    answer is the executed program output (``exe_ans``); the rounded human answer
    (``qa.answer``, e.g. ``14.1%``) is kept as ``metadata.answer_text`` because it
    states the precision the scorer rounds to.
    """
    documents: dict[str, CorpusDocument] = {}
    items: list[QAItem] = []
    for split, examples in raw.items():
        for example in examples:
            filename = example["filename"]
            if filename not in documents:
                document = convfinqa.corpus_document(example)
                documents[filename] = document.model_copy(update={"dataset": "finqa"})
            units = {unit.unit_id for unit in documents[filename].units}
            qa = example["qa"]
            answer, kind = _finqa_answer(qa["exe_ans"])
            gold = [unit_id(filename, key) for key in qa.get("gold_inds", {})]
            company, year = filename.split("/")[:2]
            items.append(
                QAItem(
                    id=f"finqa/{split}/{example['id']}",
                    dataset="finqa",
                    split=split,
                    question=qa["question"],
                    answer=answer,
                    answer_type=kind,
                    gold_document_ids=[filename],
                    gold_unit_ids=[key for key in gold if key in units],
                    program=qa.get("program") or None,
                    license=SOURCES["finqa"].license,
                    usage=SOURCES["finqa"].usage,
                    metadata={
                        "answer_text": str(qa.get("answer", "")) or None,
                        "cluster": f"{company}/{year}",
                        "unknown_gold_units": sum(key not in units for key in gold),
                    },
                )
            )
    return list(documents.values()), items


# --- Document-level SEC filing / DocFinQA adapter ------------------------------------

DEFAULT_PART_CHARS = 20_000
_ID_PART = re.compile(r"[^A-Za-z0-9._-]+")


class FilingSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str = Field(min_length=1, max_length=40)
    title: str = ""
    text: str


class FilingTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_id: str = Field(min_length=1, max_length=40)
    rows: list[list[str]] = Field(min_length=1)
    header_rows: int = Field(default=1, ge=1)
    title: str = ""
    # Section the table belongs to; tables without one form a ``tables`` section.
    section_id: str | None = None


class SecFiling(BaseModel):
    """An already-extracted filing (for example a 10-K parsed from EDGAR HTML)."""

    model_config = ConfigDict(extra="forbid")

    filing_id: str = Field(min_length=1, max_length=120)
    company: str | None = None
    cik: str | None = None
    form_type: str = "10-K"
    fiscal_year: int | None = Field(default=None, ge=1900, le=2100)
    # Publication (filing) date; this is what ``as_of`` filters on.
    filed_at: date | None = None
    source: str = Field(min_length=1, max_length=2048)
    sections: list[FilingSection] = Field(default_factory=list)
    tables: list[FilingTable] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> "SecFiling":
        sections = [section.section_id for section in self.sections]
        if len(sections) != len(set(sections)):
            raise ValueError("Duplicate filing section ids")
        tables = [table.table_id for table in self.tables]
        if len(tables) != len(set(tables)):
            raise ValueError("Duplicate filing table ids")
        unknown = {t.section_id for t in self.tables if t.section_id} - set(sections)
        if unknown:
            raise ValueError("Tables reference unknown sections")
        if not self.sections and not self.tables:
            raise ValueError("A filing needs at least one section or table")
        return self


def _slug(value: str) -> str:
    return _ID_PART.sub("-", value).strip("-") or "x"


def _paragraphs(text: str, limit: int) -> list[str]:
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        while len(paragraph) > limit:
            cut = paragraph.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            pieces.append(paragraph)
    return pieces


def filing_documents(
    filing: SecFiling,
    *,
    tenant_id: str,
    allowed_groups: Sequence[str] | None = None,
    dataset: Literal["sec_filing", "docfinqa"] = "sec_filing",
    max_part_chars: int = DEFAULT_PART_CHARS,
) -> list[CorpusDocument]:
    """Bounded documents ``<filing>/<section>/part_<n>`` with paragraph and table units.

    Sections are split on paragraph boundaries so no document exceeds
    ``max_part_chars`` (tables are never split). ``allowed_groups`` defaults to
    ``company:<company>`` when the company is known, else tenant-wide.
    """
    if max_part_chars < 1000:
        raise ValueError("max_part_chars must be at least 1000")
    groups = (
        list(allowed_groups)
        if allowed_groups is not None
        else ([f"company:{filing.company}"] if filing.company else [])
    )
    sections: dict[str, tuple[str, list[Unit | str]]] = {
        section.section_id: (section.title, list(_paragraphs(section.text, max_part_chars)))
        for section in filing.sections
    }
    for table in filing.tables:
        rows = table_rows(table.rows)
        header = min(table.header_rows, len(rows))
        rendered = render_table(rows, header)
        text = f"{table.title}\n{rendered}".strip() if table.title else rendered
        key = table.section_id or "tables"
        sections.setdefault(key, ("Tables", []))[1].append(
            Unit(
                unit_id=f"table_{_slug(table.table_id)}",
                kind="table",
                text=text,
                rows=rows,
                header_rows=header,
            )
        )
    base = f"{dataset}/{_slug(filing.filing_id)}"
    published = filing.filed_at or UNKNOWN_DATE
    label = " ".join(
        part
        for part in (
            filing.company,
            filing.form_type,
            f"FY{filing.fiscal_year}" if filing.fiscal_year else None,
        )
        if part
    )
    documents: list[CorpusDocument] = []
    for section_id, (title, blocks) in sections.items():
        parts: list[list[Unit | str]] = [[]]
        size = 0
        for block in blocks:
            length = len(block.text if isinstance(block, Unit) else block)
            if parts[-1] and size + length > max_part_chars:
                parts.append([])
                size = 0
            parts[-1].append(block)
            size += length
        for number, part in enumerate(parts, 1):
            if not part:
                continue
            document_id = f"{base}/{_slug(section_id)}/part_{number}"
            units: list[Unit] = []
            for index, block in enumerate(part):
                if isinstance(block, Unit):
                    units.append(
                        block.model_copy(update={"unit_id": unit_id(document_id, block.unit_id)})
                    )
                else:
                    units.append(
                        Unit(unit_id=unit_id(document_id, f"p{index}"), kind="text", text=block)
                    )
            heading = " - ".join(part for part in (label, title) if part) or filing.filing_id
            documents.append(
                CorpusDocument(
                    id=document_id,
                    tenant_id=tenant_id,
                    title=f"{heading} (part {number})"[:500],
                    text="\n\n".join(unit.text for unit in units),
                    source=filing.source,
                    published_at=published,
                    allowed_groups=groups,
                    dataset=dataset,
                    company=filing.company,
                    fiscal_year=filing.fiscal_year,
                    units=units,
                )
            )
    if not documents:
        raise ValueError("Filing produced no non-empty documents")
    return documents


# DocFinQA rows: one question with its full filing as ``Context``. Field names follow
# the public release card as understood when written; verify them against the pinned
# upstream revision (and its license) before use. Lower-case aliases are accepted.
DOCFINQA_FIELDS: dict[str, tuple[str, ...]] = {
    "context": ("Context", "context"),
    "question": ("Question", "question"),
    "answer": ("Answer", "answer"),
    "program": ("Program", "program"),
}


def _field(row: Mapping[str, Any], name: str, *, required: bool = True) -> Any:
    for key in DOCFINQA_FIELDS[name]:
        if key in row and row[key] is not None:
            return row[key]
    if required:
        raise ValueError(f"DocFinQA row lacks the {name!r} field")
    return None


def docfinqa_build(
    rows: Iterable[Mapping[str, Any]],
    *,
    split: str,
    license: str,
    usage: Usage,
    source: str,
    tenant_id: str = "docfinqa",
    max_part_chars: int = DEFAULT_PART_CHARS,
) -> tuple[list[CorpusDocument], list[QAItem]]:
    """Deduplicated filing documents and filing-level QA items from DocFinQA rows.

    DocFinQA gives no filing identity, company or filing date, so filings are keyed
    by the SHA-256 of their context, ``published_at`` is ``UNKNOWN_DATE`` and gold
    evidence is the whole filing (every part): retrieval metrics on these items are
    filing-level, not page-level. License and usage must be stated by the caller.
    """
    documents: dict[str, list[CorpusDocument]] = {}
    items: list[QAItem] = []
    for index, row in enumerate(rows):
        context = str(_field(row, "context"))
        question = str(_field(row, "question")).strip()
        raw_answer = _field(row, "answer")
        program = _field(row, "program", required=False)
        if not question:
            raise ValueError(f"DocFinQA row {index} has an empty question")
        digest = sha256_text(context)
        filing_id = digest[:24]
        if filing_id not in documents:
            filing = SecFiling(
                filing_id=filing_id,
                source=source,
                sections=[FilingSection(section_id="body", text=context)],
            )
            documents[filing_id] = filing_documents(
                filing,
                tenant_id=tenant_id,
                allowed_groups=[],
                dataset="docfinqa",
                max_part_chars=max_part_chars,
            )
        if isinstance(raw_answer, int | float) and not isinstance(raw_answer, bool):
            answer, kind = format_number(raw_answer), answer_type(format_number(raw_answer))
        else:
            answer = str(raw_answer).strip()
            kind = answer_type(answer)
        items.append(
            QAItem(
                id=f"docfinqa/{split}/{index}",
                dataset="docfinqa",
                split=split,
                question=question,
                answer=answer,
                answer_type=kind,
                gold_document_ids=[document.id for document in documents[filing_id]],
                program=str(program) if program else None,
                license=license,
                usage=usage,
                metadata={
                    "gold_granularity": "filing",
                    "cluster": f"docfinqa/{filing_id}",
                    "context_sha256": digest,
                },
            )
        )
    return [document for group in documents.values() for document in group], items


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a (possibly very large) JSONL file without loading it."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path.name} line {number} is not a JSON object")
            yield record
