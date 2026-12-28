"""Retrieved chunks as the headed passages of one page, for a reader that copies numbers.

A chunk is often a few rows without the caption that gives their scale, or half of a sentence.
``assemble`` shows the wider ``parent_text`` that was indexed with the same chunk, and therefore
under the same access rules, as long as the budget lasts. A citation of a widened passage quotes
the widened text, so a figure is always found in the quote of the evidence it is cited from.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ledger_rag.core.models import MAX_QUOTE_CHARS, Chunk, Citation

MAX_HEADING_CHARS = 200
# Lines that would look like a part of the prompt or of a reply when a document contains them.
_PROTOCOL = re.compile(
    r"^([^\w\n]*(?:program|facts|page|question|solved examples|conversation so far))\s*:",
    re.I | re.M,
)


@dataclass(frozen=True)
class Source:
    """An authorized chunk under the citation id that the answer may use for it."""

    citation: Citation
    chunk: Chunk


@dataclass(frozen=True)
class ShownPassage:
    citation: Citation
    company: str
    text: str
    """Heading and quote as the reader sees them; positions count in ``citation.quote``."""


def defuse(text: str) -> str:
    """Document or history text without lines that imitate the reader's own format."""
    return _PROTOCOL.sub(r"\1 -", text)


def _squash(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class _Candidate:
    source: Source
    rank: int
    text: str

    @property
    def document(self) -> tuple[str, str]:
        chunk = self.source.chunk
        return chunk.tenant_id, chunk.document_id

    @property
    def page(self) -> str:
        return self.source.chunk.metadata.get("page", "")


def assemble(sources: Sequence[Source], max_chars: int) -> list[ShownPassage]:
    """The passages of ``sources``, best first, within ``max_chars`` of evidence text."""
    kept: list[_Candidate] = []
    seen: set[tuple[str, str]] = set()
    left = max_chars
    for rank, source in enumerate(sources):
        text = source.chunk.text[:MAX_QUOTE_CHARS]
        key = (source.chunk.title, _squash(text))
        if key in seen or len(text) > left:
            continue
        seen.add(key)
        left -= len(text)
        kept.append(_Candidate(source, rank, text))
    for candidate in list(kept):  # In rank order: the best passages are widened first.
        if candidate not in kept:
            continue  # part of a better passage that was widened
        parent = candidate.source.chunk.parent_text[:MAX_QUOTE_CHARS]
        inside = _squash(parent)
        if len(parent) <= len(candidate.text) or _squash(candidate.text) not in inside:
            continue
        covered = [
            other
            for other in kept
            if other.document == candidate.document and _squash(other.text) in inside
        ]
        extra = len(parent) - sum(len(other.text) for other in covered)
        if extra > left:
            continue
        left -= extra
        kept[kept.index(candidate)] = replace(candidate, text=parent)
        kept = [item for item in kept if item not in covered]
    pages: dict[tuple[tuple[str, str], str], list[_Candidate]] = {}
    for candidate in kept:
        pages.setdefault((candidate.document, candidate.page), []).append(candidate)
    return [
        _shown(candidate)
        for page in pages.values()
        for candidate in sorted(page, key=lambda item: item.source.chunk.ordinal)
    ]


def _shown(candidate: _Candidate) -> ShownPassage:
    source = candidate.source
    metadata = source.chunk.metadata
    company, year = metadata.get("company", ""), metadata.get("fiscal_year", "")
    parts = [source.citation.title]
    for value, shown in (
        (company, company),
        (year, f"fiscal year {year}"),
        (candidate.page, f"page {candidate.page}"),
        (metadata.get("section", ""), metadata.get("section", "")),
    ):
        if value and value.lower() not in parts[0].lower():
            parts.append(shown)
    heading = defuse(_squash(", ".join(parts))[:MAX_HEADING_CHARS])
    citation = source.citation
    if citation.quote != candidate.text:
        citation = citation.model_copy(update={"quote": candidate.text})
    return ShownPassage(citation, company, f"{heading}\n{defuse(candidate.text)}")
