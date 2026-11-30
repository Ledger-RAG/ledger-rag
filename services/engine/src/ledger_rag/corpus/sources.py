"""Source connectors: every source yields canonical ``Document`` records.

Benchmark datasets come through the pinned, SHA-256-verified dataset registry;
customer data comes through JSONL of ``Document`` records (one per line) or a
``files`` directory whose ``manifest.jsonl`` lists raw filings (HTML, PDF, Markdown,
CSV, text) that the parser registry turns into documents. New
connectors (object storage, SEC EDGAR filings, document stores) implement the same
generator contract, so validation, chunking, indexing and promotion stay shared.
"""

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ledger_rag.core.models import Document
from ledger_rag.corpus.spec import CorpusSpec
from ledger_rag.evaluation.datasets.build import NORMALIZED, run
from ledger_rag.evaluation.datasets.fetch import fetch_verified
from ledger_rag.evaluation.datasets.schema import CorpusDocument
from ledger_rag.ingestion.parsers import ParseError, ParserRegistry, default_registry
from ledger_rag.ingestion.parsers.base import MAX_BYTES
from ledger_rag.ingestion.parsers.documents import parse_document


class SourceError(ValueError):
    """The source cannot produce documents; never echoes document content."""


def _dataset_documents(spec: CorpusSpec, data_root: Path) -> Iterator[Document]:
    name = spec.source.name
    raw = data_root / name
    if name != "finqa" and name not in NORMALIZED:
        raise SourceError(f"Dataset {name!r} has no corpus adapter")
    fetch_verified(name, raw)
    if name == "finqa":
        from ledger_rag.evaluation.benchmarks.finqa import load

        corpus, _ = load(raw)
        yield from corpus.documents.values()
        return
    normalized = raw / "normalized"
    run(name, raw, normalized, None)  # deterministic; re-verifies the raw artifacts
    fields = set(spec.processing.metadata)
    with (normalized / "documents.jsonl").open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = CorpusDocument.model_validate_json(line)
            except ValidationError:
                raise SourceError(f"{name}: invalid normalized document at line {number}") from None
            document = record.to_document()
            if fields:
                described = record.descriptive_metadata()
                extra = {key: value for key, value in described.items() if key in fields}
                document = document.model_copy(update={"metadata": {**document.metadata, **extra}})
            yield document


def _jsonl_documents(spec: CorpusSpec, data_root: Path) -> Iterator[Document]:
    path = (data_root / spec.source.path).resolve()
    if not path.is_relative_to(data_root.resolve()):
        raise SourceError("JSONL source must stay inside the data root")
    if not path.is_file():
        raise SourceError(f"JSONL source {spec.source.path} does not exist")
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield Document.model_validate_json(line)
            except ValidationError:
                raise SourceError(f"Invalid document at JSONL line {number}") from None


class ManifestEntry(BaseModel):
    """One raw file of a ``files`` source; ``published_at`` is never inferred."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    file: str = Field(min_length=1, max_length=512)
    id: str = Field(min_length=1, max_length=200)
    published_at: date
    title: str | None = Field(default=None, max_length=500)
    source: str | None = Field(default=None, max_length=2048)
    allowed_groups: list[str] = Field(default_factory=list, max_length=100)
    metadata: dict[str, str] = Field(default_factory=dict)


def _file_documents(
    spec: CorpusSpec, data_root: Path, registry: ParserRegistry | None = None
) -> Iterator[Document]:
    registry = registry or default_registry()
    root = (data_root / spec.source.path).resolve()
    if not root.is_relative_to(data_root.resolve()):
        raise SourceError("Files source must stay inside the data root")
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise SourceError(f"Files source {spec.source.path} has no manifest.jsonl")
    with manifest.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = ManifestEntry.model_validate(json.loads(line))
            except (ValidationError, ValueError):
                raise SourceError(f"Invalid manifest entry at line {number}") from None
            path = (root / entry.file).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise SourceError(f"Manifest line {number} names a file outside the source")
            if path.stat().st_size > MAX_BYTES:
                raise SourceError(
                    f"Manifest line {number}: document exceeds {MAX_BYTES // 1_000_000} MB"
                )
            try:
                document, _ = parse_document(
                    registry,
                    path.read_bytes(),
                    path.name,
                    document_id=entry.id,
                    tenant_id=spec.tenant,
                    published_at=entry.published_at,
                    source=entry.source or f"file:{entry.file}",
                    parser=spec.source.parser,
                    title=entry.title,
                    allowed_groups=entry.allowed_groups,
                    metadata=entry.metadata,
                )
            except (ParseError, ValidationError) as exc:
                raise SourceError(
                    f"Manifest line {number}: {type(exc).__name__}: "
                    f"{exc if isinstance(exc, ParseError) else 'invalid document'}"
                ) from None
            yield document


def load_documents(spec: CorpusSpec, data_root: Path) -> Iterator[Document]:
    if spec.source.kind == "dataset":
        return _dataset_documents(spec, data_root)
    if spec.source.kind == "files":
        return _file_documents(spec, data_root)
    return _jsonl_documents(spec, data_root)


def apply_access_policy(document: Document, spec: CorpusSpec) -> Document:
    """Give documents without an ACL the corpus default groups; never widen an ACL."""
    if document.allowed_groups or not spec.access.default_groups:
        return document
    return document.model_copy(update={"allowed_groups": list(spec.access.default_groups)})
