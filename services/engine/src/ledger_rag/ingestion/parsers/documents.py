"""Parsed files to canonical ``Document`` records, and chunk provenance.

``published_at`` is the publication date and is never guessed from the file: callers
supply it (corpus manifests carry it per file). The document records which parser
produced the text so chunking can attach section metadata.
"""

from datetime import date

from ledger_rag.core.models import Chunk, Document
from ledger_rag.ingestion.parsers.base import ParseError, ParserRegistry
from ledger_rag.ingestion.parsers.model import ParsedDocument

MAX_TEXT_CHARS = 1_000_000
MAX_TITLE_CHARS = 500


def to_document(
    parsed: ParsedDocument,
    *,
    document_id: str,
    tenant_id: str,
    published_at: date,
    source: str,
    title: str | None = None,
    allowed_groups: list[str] | None = None,
    metadata: dict[str, str] | None = None,
) -> Document:
    chosen = (title or parsed.title or document_id).strip()
    return Document(
        id=document_id,
        tenant_id=tenant_id,
        title=chosen[:MAX_TITLE_CHARS],
        text=parsed.text,
        source=source,
        published_at=published_at,
        allowed_groups=allowed_groups or [],
        metadata={"parser": parsed.parser, "format": parsed.format, **(metadata or {})},
    )


def parse_document(
    registry: ParserRegistry,
    data: bytes,
    filename: str,
    *,
    document_id: str,
    tenant_id: str,
    published_at: date,
    source: str,
    parser: str = "auto",
    title: str | None = None,
    allowed_groups: list[str] | None = None,
    metadata: dict[str, str] | None = None,
) -> tuple[Document, ParsedDocument]:
    parsed = registry.parse(data, filename, parser=parser)
    if len(parsed.text) > MAX_TEXT_CHARS:
        raise ParseError(f"Parsed text exceeds {MAX_TEXT_CHARS} characters")
    document = to_document(
        parsed,
        document_id=document_id,
        tenant_id=tenant_id,
        published_at=published_at,
        source=source,
        title=title,
        allowed_groups=allowed_groups,
        metadata=metadata,
    )
    return document, parsed


def annotate_chunks(parsed: ParsedDocument, chunks: list[Chunk]) -> list[Chunk]:
    """Add ``pages`` and ``section`` metadata to chunks of ``parsed.text`` (v1 or v2).

    A chunk is located by its text in the parsed text; chunks that cannot be located
    (overlap windows rewrite whitespace) keep their metadata unchanged.
    """
    annotated: list[Chunk] = []
    cursor = 0
    for chunk in chunks:
        start = parsed.text.find(chunk.text[:80], cursor)
        if start < 0:
            annotated.append(chunk)
            continue
        cursor = start
        covered = parsed.provenance(start, start + len(chunk.text))
        extra: dict[str, str] = {}
        pages = covered["pages"]
        if pages:
            extra["pages"] = _range(pages)
        sections = covered["sections"]
        if sections:
            extra["section"] = str(sections[0])[:200]
        annotated.append(chunk.model_copy(update={"metadata": {**chunk.metadata, **extra}}))
    return annotated


def _range(pages: list[int] | list[str]) -> str:
    numbers = sorted(int(p) for p in pages)
    return str(numbers[0]) if numbers[0] == numbers[-1] else f"{numbers[0]}-{numbers[-1]}"
