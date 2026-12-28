"""``ledger ingest``: files and folders into the served index, one document at a time.

Document ids are paths relative to the folder named on the command line, so running the
same command again replaces only what changed. A value given neither by the manifest nor
by a flag keeps what is stored; an ACL is never widened that way. A publication date is
never invented: without a manifest value or ``--published``, an unchanged document keeps
its stored date and a new or changed one is dated by the file's modification time (UTC),
which the output says.
"""

import argparse
import asyncio
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document, Principal
from ledger_rag.corpus.promotion import diff_documents
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.ingestion.parsers import ParseError, ParserRegistry, default_registry
from ledger_rag.ingestion.parsers.base import EXTENSIONS, MAX_BYTES
from ledger_rag.ingestion.parsers.documents import parse_document
from ledger_rag.observability.audit import AuditEventType, AuditLogger
from ledger_rag.retrieval.qdrant import INCONSISTENT_ACL, QdrantRetriever, RetrievalError
from ledger_rag.security.boundary import (
    audit_doc_ids,
    make_audit_logger,
    make_redactor,
    record_pii,
    screen_document,
)
from ledger_rag.security.pii import PiiRedactor

# Failures that every further file would hit too.
SYSTEMIC = frozenset(
    {"index_unavailable", "index_incompatible", "index_missing", "embedding_unavailable"}
)


class ManifestEntry(BaseModel):
    """Per-file values; ``file`` is the path relative to the ingested folder."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    file: str = Field(min_length=1, max_length=512)
    published_at: date | None = None
    title: str | None = Field(default=None, max_length=500)
    company: str | None = Field(default=None, min_length=1, max_length=200)
    allowed_groups: list[str] | None = Field(default=None, max_length=100)


def read_manifest(path: Path) -> dict[str, ManifestEntry]:
    entries: dict[str, ManifestEntry] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = ManifestEntry.model_validate_json(line)
        except ValidationError:
            raise ValueError(f"Invalid manifest entry at line {number}") from None
        if entry.file in entries:
            raise ValueError(f"Manifest line {number} repeats a file")
        entries[entry.file] = entry
    return entries


@dataclass(frozen=True)
class Source:
    path: Path
    name: str  # relative to the folder given; the document id


def discover(paths: list[Path], manifest: Path | None) -> tuple[list[Source], list[str], list[str]]:
    """``(files to ingest, skipped names, errors)``; hidden files and folders are ignored."""
    found: list[Source] = []
    skipped: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    excluded = manifest.resolve() if manifest else None

    def add(path: Path, name: str) -> None:
        if name in seen:
            errors.append(f"{name}: a second file has the same id; ingest their common folder")
        else:
            seen.add(name)
            found.append(Source(path, name))

    for root in paths:
        if root.is_file():
            add(root, root.name)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                relative = path.relative_to(root)
                name = relative.as_posix()
                if any(part.startswith(".") for part in relative.parts) or not path.is_file():
                    continue
                if path.resolve() == excluded:
                    continue
                if not path.resolve().is_relative_to(root.resolve()):
                    errors.append(f"{name}: links outside the folder")
                elif path.suffix.lower() not in EXTENSIONS:
                    skipped.append(name)
                else:
                    add(path, name)
        else:
            errors.append(f"{root}: no such file or folder")
    return found, skipped, errors


Screened = tuple[Document, dict[str, int]]


class Ingestion:
    def __init__(
        self,
        settings: Settings,
        store: QdrantRetriever,
        principal: Principal,
        args: argparse.Namespace,
        registry: ParserRegistry,
        pii: PiiRedactor,
        audit: AuditLogger | None,
    ) -> None:
        self.settings, self.store, self.principal, self.args = settings, store, principal, args
        self.registry, self.pii, self.audit = registry, pii, audit
        self.versions: dict[str, dict[str, str]] = {}
        self.acls: dict[str, list[str]] = {}
        self.heads: dict[str, dict[str, Any]] = {}

    async def load_index(self) -> None:
        tenant = self.principal.tenant_id
        await self.store.bootstrap()
        self.versions, self.acls = await self.store.chunk_index(
            self.settings.qdrant_collection, tenant
        )
        self.heads = {h["document_id"]: h for h in await self.store.document_heads(tenant)}

    def _groups(self, name: str, entry: ManifestEntry | None) -> list[str]:
        if entry is not None and entry.allowed_groups is not None:
            return entry.allowed_groups
        if self.args.groups:
            return list(self.args.groups)
        stored = self.acls.get(name, [])
        if INCONSISTENT_ACL in stored:
            raise ValueError("its stored chunks disagree on access; pass --group")
        return stored

    def _parse(
        self,
        source: Source,
        entry: ManifestEntry | None,
        groups: list[str],
        published: date,
        basis: str,
    ) -> Document:
        company = (
            (entry.company if entry else None)
            or self.args.company
            or _metadata(self.heads.get(source.name)).get("company")
        )
        if source.path.stat().st_size > MAX_BYTES:
            raise ParseError(f"Document exceeds {MAX_BYTES // 1_000_000} MB")
        document, _ = parse_document(
            self.registry,
            source.path.read_bytes(),
            source.path.name,
            document_id=source.name,
            tenant_id=self.principal.tenant_id,
            published_at=published,
            source=f"file:{source.name}",
            title=entry.title if entry else None,
            allowed_groups=groups,
            metadata={"published_basis": basis} | ({"company": company} if company else {}),
        )
        return document

    def _unchanged(self, document: Document) -> tuple[bool, bool]:
        """``(same content and chunks, ACL differs)`` against the index."""
        name = document.id
        if name not in self.versions:
            return False, False
        diff = diff_documents(
            [document],
            {name: self.versions[name]},
            base_acl={name: self.acls[name]},
            profile=self.settings.chunk_profile,
        )
        return name in diff.unchanged, name in diff.acl_changed

    async def _screened(self, document: Document, request_id: str) -> Screened:
        screened, counts, blocked = screen_document(self.pii, document)
        if screened is None:
            await self._record_pii(document.id, counts, request_id, blocked=True)
            raise ValueError("blocked by the PII policy" if blocked else "too large once redacted")
        return screened, counts

    async def _record_pii(
        self, document_id: str, counts: dict[str, int], request_id: str, *, blocked: bool
    ) -> None:
        await record_pii(
            self.audit,
            self.pii,
            self.principal,
            counts,
            blocked=blocked,
            boundary="ingest",
            request_id=request_id,
            doc_ids=[document_id],
        )

    async def _document(
        self, source: Source, entry: ManifestEntry | None, request_id: str
    ) -> Screened:
        """The document to store and what the PII policy redacted in it."""
        groups = self._groups(source.name, entry)
        head = self.heads.get(source.name)
        published, basis = None, ""
        if entry is not None and entry.published_at is not None:
            published, basis = entry.published_at, "manifest"
        elif self.args.published is not None:
            published, basis = self.args.published, "flag"
        if published is None and head is not None:
            # An unchanged document keeps its date; changed content must not inherit it.
            stored = date.fromisoformat(head["published_at"])
            stored_basis = _metadata(head).get("published_basis", "")
            document = await asyncio.to_thread(
                self._parse, source, entry, groups, stored, stored_basis
            )
            screened = await self._screened(document, request_id)
            if self._unchanged(screened[0])[0]:
                return screened
        if published is None:
            modified = source.path.stat().st_mtime
            published, basis = datetime.fromtimestamp(modified, UTC).date(), "file_mtime"
        document = await asyncio.to_thread(self._parse, source, entry, groups, published, basis)
        return await self._screened(document, request_id)

    async def one(self, source: Source, entry: ManifestEntry | None) -> tuple[str, Document]:
        request_id = str(uuid.uuid4())
        document, redacted = await self._document(source, entry, request_id)
        same, acl_changed = self._unchanged(document)
        if same and not acl_changed:
            return "unchanged", document
        event = AuditEventType.ACL_CHANGE if same else AuditEventType.DOCUMENT_INGEST

        async def record(outcome: str) -> None:
            if self.audit is not None:
                await self.audit.arecord(
                    event,
                    principal=self.principal,
                    request_id=request_id,
                    doc_ids=audit_doc_ids([document.id]),
                    outcome=outcome,
                    decisions={"documents": 1},
                )

        chunks = [] if same else chunk_document(document, profile=self.settings.chunk_profile)
        if redacted and not same:
            await self._record_pii(document.id, redacted, request_id, blocked=False)
        await record("pending")
        try:
            if same:
                await self.store.update_document_acl(
                    document.tenant_id, document.id, document.allowed_groups
                )
            else:
                await self.store.upsert(chunks)
        except BaseException:
            await record("failed")
            raise
        await record("success")
        if same:
            return "access updated", document
        return ("updated" if source.name in self.versions else "added"), document


def _metadata(head: Mapping[str, Any] | None) -> Mapping[str, str]:
    metadata = head.get("metadata") if head else None
    return metadata if isinstance(metadata, Mapping) else {}


def _why(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        fields = sorted({str(error["loc"][0]) for error in exc.errors(include_input=False)})
        return f"invalid document fields: {', '.join(fields)}"
    if isinstance(exc, OSError):
        return f"cannot be read ({type(exc).__name__})"
    return str(exc)


async def run(
    settings: Settings, args: argparse.Namespace, registry: ParserRegistry | None = None
) -> int:
    if settings.retrieval_backend != "qdrant":
        raise ValueError("ingest needs LEDGER_RETRIEVAL_BACKEND=qdrant; memory keeps no data")
    if settings.chunk_profile == "v3":
        raise ValueError("Chunk profile v3 collections are written by the corpus pipeline only")
    if settings.auth_mode != "demo" and not args.tenant:
        raise ValueError("--tenant is required when users come from an identity provider")
    tenant = args.tenant or settings.demo_tenant
    manifest = read_manifest(args.manifest) if args.manifest else {}
    sources, skipped, errors = discover(args.paths, args.manifest)
    names = {source.name for source in sources}
    errors += [f"{name}: in the manifest but not found" for name in manifest if name not in names]
    for name in skipped:
        print(f"skipped  {name}: unsupported format")
    for error in errors:
        print(f"FAILED   {error}")
    if not sources:
        print("Nothing to ingest.")
        return 1
    store = QdrantRetriever(settings)
    totals: Counter[str] = Counter(failed=len(errors), skipped=len(skipped))
    dated_by_file = 0
    try:
        ingestion = Ingestion(
            settings,
            store,
            Principal(subject="ledger-cli", tenant_id=tenant, roles=["admin"]),
            args,
            registry or default_registry(),
            make_redactor(settings),
            make_audit_logger(settings),
        )
        await ingestion.load_index()
        for source in sources:
            try:
                outcome, document = await ingestion.one(source, manifest.get(source.name))
            except (ValueError, OSError, RetrievalError) as exc:
                totals["failed"] += 1
                print(f"FAILED   {source.name}: {_why(exc)}")
                if isinstance(exc, RetrievalError) and exc.reason in SYSTEMIC:
                    print("Stopping: the other files would fail the same way.")
                    break
                continue
            totals[outcome] += 1
            note = ""
            if document.metadata.get("published_basis") == "file_mtime":
                dated_by_file += 1
                note = " from the file's modification time"
            print(f"{outcome:<8} {source.name}: published {document.published_at}{note}")
    finally:
        await store.close()
    order = ("added", "updated", "access updated", "unchanged", "skipped", "failed")
    print(", ".join(f"{totals[name]} {name}" for name in order if totals[name]))
    if dated_by_file:
        print(
            f"{dated_by_file} document(s) are dated by file modification time, which as_of "
            "filters use; give real publication dates with --published or --manifest."
        )
    groups = set(args.groups or [])
    if settings.auth_mode == "demo" and (
        tenant != settings.demo_tenant or (groups and not groups & set(settings.demo_groups))
    ):
        print(
            "note: the local user (LEDGER_DEMO_TENANT, LEDGER_DEMO_GROUPS) cannot read what "
            "was ingested with this tenant or these groups."
        )
    return 1 if totals["failed"] else 0
