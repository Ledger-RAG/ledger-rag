"""Hierarchical parent-child chunking for financial filings, plus parent expansion.

Opt-in and composable: nothing here changes ``chunk_document`` or the configured chunk
profiles. Indexing child chunks with this module defines a new text rendering, so it
needs its own collection (index identity ``HIERARCHICAL_PROFILE``) and an explicit
migration; readiness never rewrites index settings.

Structure
---------
* A filing is parsed line by line into headings (Markdown ``#``, ``PART``, ``Item 7``
  and ALL-CAPS lines), unit-scale lines (``(in millions)``), pipe tables and prose.
  Headings form a breadcrumb such as ``Item 7 > Results of Operations > Revenue``.
* **Parents** are bounded context blocks: a section's blocks packed up to
  ``parent_chars``. Every parent starts with its breadcrumb and unit-scale header.
  Tables are atomic: a table is never split unless it alone exceeds ``parent_chars``,
  and then only between rows with the header rows repeated. A row is never cut.
* **Children** are small, precise chunks for dense and sparse matching. Table children
  hold whole rows plus the repeated header and are indexed as the row-wise
  linearization used by chunk profile v2; prose children are sentence packs. Every
  child's evidence ``text`` starts with its breadcrumb and the verbatim unit line (for
  example ``(in millions, except per share amounts)``), so a child is citable on its own
  even when its parent cannot be used; ``metadata["unit_scale"]`` is only the normalized
  ``(in millions)``. A child links to its parent through ``metadata["parent_id"]``.
* Prose is split at token boundaries; a token is never cut, so figures stay intact. A table
  whose header exceeds half the chunk budget is rejected (``ValueError``) rather than
  copied into every row group, and the rendered evidence is capped relative to the input.

Retrieval
---------
``ParentChildExpander`` turns top-k child hits into bounded, deduplicated parent
contexts. Every parent is re-checked with ``authorized()`` (tenant, group ACL and
publication date) and must belong to the same document as the child that led to it.
A missing or rejected parent keeps the already authorized children and is counted; a
store failure propagates, it is never swallowed. Every distinct child hit is retained:
only children whose evidence the accepted parent or window actually contains are folded
into it, the others are returned individually under the same hit and character budgets.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ledger_rag.core.models import (
    MAX_METADATA_VALUE_CHARS,
    Chunk,
    Document,
    Hit,
    Principal,
    QueryRequest,
)
from ledger_rag.ingestion.chunking import linearize_table
from ledger_rag.retrieval.memory import authorized

HIERARCHICAL_PROFILE = "hierarchical-v1"
META_ROLE = "role"
META_PARENT = "parent_id"
META_BREADCRUMB = "breadcrumb"
META_SCALE = "unit_scale"
META_PROFILE = "chunk_profile"
META_TRUNCATED = "truncated"
RESERVED_METADATA = frozenset({META_ROLE, META_PARENT, META_BREADCRUMB, META_SCALE, META_PROFILE})
CRUMB_CHARS = 60
MAX_EXPANSION_INPUT = 50
APPROX_CHARS_PER_TOKEN = 4
MAX_UNIT_CHARS = 160  # longest unit/scale line kept verbatim in evidence headers
MAX_OUTPUT_FACTOR = 8  # rendered evidence may be at most this multiple of the document text
MAX_OUTPUT_SLACK = 16_384  # plus a fixed allowance for breadcrumb and unit headers
MAX_CHUNKS = 20_000

_MARKDOWN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PART = re.compile(r"^part\s+([ivx]+)\b[\s.:—–-]*(.*)$", re.IGNORECASE)
_ITEM = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b[\s.:—–-]*(.*)$", re.IGNORECASE)
_SCALE = re.compile(r"\bin\s+(thousands|millions|billions|trillions)\b", re.IGNORECASE)
_SCALE_LINE = re.compile(
    r"^\(?\s*(?:u\.?s\.?\s*)?(?:\$|usd|dollars|amounts)?\s*\(?\s*in\s+"
    r"(?:thousands|millions|billions|trillions)\b[^\n\d]{0,60}$",
    re.IGNORECASE,
)
_SEPARATOR = re.compile(r"\s*\|[\s:|-]+\|\s*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_CAPTION_CUE = re.compile(r"\btables?\b|\bin (?:thousands|millions|billions)\b", re.IGNORECASE)
_SMALL_WORDS = frozenset({"of", "and", "the", "in", "on", "for", "to", "a", "an"})
_PROSE_MARK = re.compile(r"[$%€£¥]")
# A token that must stay attached to its neighbour: a bare sign or currency symbol joins the
# number after it; a percent sign, closing bracket or unit word joins the number before it.
_LEADING_MARK = re.compile(r"^[(\[$€£¥+\-−–~<>]+$")
_TRAILING_UNIT = re.compile(
    r"^(?:[%)\]]+|(?:percent|pct|bps|basis|points?|x|thousands?|millions?|billions?|trillions?|"
    r"shares?|units?)\b)",
    re.IGNORECASE,
)
_PART_LEVEL, _ITEM_LEVEL, _TEXT_LEVEL = 1, 2, 3


@dataclass(frozen=True)
class HierarchicalConfig:
    child_chars: int = 600
    parent_chars: int = 4000

    def __post_init__(self) -> None:
        if self.child_chars < 120 or self.parent_chars < self.child_chars:
            raise ValueError("Invalid hierarchical chunk sizes")


@dataclass(frozen=True)
class HierarchicalChunks:
    """Parents (stored, never embedded) and children (embedded and searched)."""

    parents: list[Chunk]
    children: list[Chunk]

    def parent_map(self) -> dict[str, Chunk]:
        return {parent.id: parent for parent in self.parents}


@dataclass(frozen=True)
class _Block:
    kind: Literal["prose", "table"]
    text: str
    path: tuple[str, ...]
    scale: str | None  # the original unit/scale line, verbatim (never rewritten)
    crumb: str = ""


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _heading(line: str) -> tuple[int, str] | None:
    """``(level, title)`` for a heading line; deeper headings have larger levels."""
    if match := _MARKDOWN.match(line):
        return _TEXT_LEVEL + len(match.group(1)) - 1, _clip(match.group(2), CRUMB_CHARS)
    if _PROSE_MARK.search(line):
        return None  # figures or currency mean evidence text, never a title
    if match := _PART.match(line):
        rest = match.group(2).strip()
        if len(line) > 100:
            return None
        return _PART_LEVEL, _clip(
            f"Part {match.group(1).upper()}" + (f". {rest}" if rest else ""), 80
        )
    if match := _ITEM.match(line):
        rest = match.group(2).strip()
        title = f"Item {match.group(1).upper()}" + (f". {rest}" if rest else "")
        # A long "Item" line is a sentence that happens to start with the word.
        return (_ITEM_LEVEL, _clip(title, 80)) if len(line) <= 100 else None
    letters = [c for c in line if c.isalpha()]
    if (
        4 <= len(line) <= 80
        and len(letters) >= 4
        and line.isupper()
        and not line.endswith(".")
        and not any(c.isdigit() for c in line)
    ):
        return _TEXT_LEVEL, _clip(_title_case(line), CRUMB_CHARS)
    return None


def _title_case(line: str) -> str:
    words = line.lower().split()
    return " ".join(
        word if number and word in _SMALL_WORDS else word.capitalize()
        for number, word in enumerate(words)
    )


def _scale_text(match: re.Match[str]) -> str:
    return f"(in {match.group(1).lower()})"


def _normalized_scale(unit: str | None) -> str | None:
    """Supplemental ``(in millions)`` metadata derived from a verbatim unit line."""
    found = _SCALE.search(unit) if unit else None
    return _scale_text(found) if found else None


def _header_unit(header_row: str, found: re.Match[str]) -> str:
    """The verbatim table cell that states the scale, else the normalized scale."""
    for cell in header_row.split("|"):
        cell = cell.strip()
        if _SCALE.search(cell) and len(cell) <= MAX_UNIT_CHARS:
            return cell
    return _scale_text(found)


def _caption_crumb(prose: str | None) -> str:
    """A short table label from the sentence that introduces it, else ``Table``."""
    if prose:
        sentence = _SENTENCE.split(prose.strip())[-1].strip().rstrip(":.").strip()
        if _CAPTION_CUE.search(sentence) and len(sentence) >= 3:
            return _clip(sentence, CRUMB_CHARS)
    return "Table"


def _is_separator(line: str) -> bool:
    return bool(_SEPARATOR.fullmatch(line))


def _parse(text: str) -> list[_Block]:
    blocks: list[_Block] = []
    # (level, title, unit scale, all-caps heading); the sentinel root carries the scale
    # of text before any heading. A scale lives and dies with the heading that set it.
    stack: list[tuple[int, str, str | None, bool]] = [(0, "", None, False)]
    state: dict[str, str | None] = {"last": None}
    fresh = [False]  # the innermost heading has no content yet
    prose: list[str] = []
    table: list[str] = []

    def path() -> tuple[str, ...]:
        return tuple(title for _, title, _, _ in stack[1:])

    def scale() -> str | None:
        return stack[-1][2]

    def set_scale(value: str | None) -> None:
        level, title, _, caps = stack[-1]
        stack[-1] = (level, title, value, caps)

    def flush_prose() -> None:
        if prose:
            paragraph = " ".join(" ".join(prose).split())
            blocks.append(_Block("prose", paragraph, path(), scale()))
            state["last"] = paragraph
            fresh[0] = False
            prose.clear()

    def flush_table() -> None:
        if not table:
            return
        if len(table) < 2:
            prose.extend(table)  # a lone pipe line is prose, like chunk_document
        else:
            header_scale = _SCALE.search(table[0])
            if header_scale:
                set_scale(_header_unit(table[0], header_scale))
            blocks.append(
                _Block("table", "\n".join(table), path(), scale(), _caption_crumb(state["last"]))
            )
            state["last"] = None
            fresh[0] = False
        table.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush_table()
            flush_prose()
            continue
        if line.startswith("|"):
            flush_prose()
            table.append(line)
            continue
        flush_table()
        if heading := _heading(line):
            flush_prose()
            level, title = heading
            caps = level == _TEXT_LEVEL and title == _title_case(line)
            top = stack[-1]
            if caps and top[3]:
                # A caps line right after a caps line nests (statement > subsection); after
                # content it is a sibling of that caps heading, never of its parents.
                level = top[0] + 1 if fresh[0] else top[0]
            while len(stack) > 1 and stack[-1][0] >= level:
                stack.pop()
            inherited = stack[-1][2]
            stack.append((level, title, inherited, caps))
            state["last"] = None
            fresh[0] = True
            continue
        if _SCALE_LINE.match(line) and len(line) <= MAX_UNIT_CHARS:
            flush_prose()
            # Keep the whole line: "(in millions, except per share amounts)" is evidence.
            set_scale(line if _SCALE.search(line) else None)
            continue
        if _SCALE.search(line) and len(line) <= MAX_UNIT_CHARS and not prose:
            set_scale(line)  # "The following table (in millions):"
        prose.append(line)
    flush_table()
    flush_prose()
    return blocks


def _table_groups(table: str, limit: int) -> list[str]:
    """Whole-row groups that fit ``limit`` with the header repeated; rows are never cut.

    The repeated header may take at most half of ``limit``: a larger header would be copied
    into every group and multiply the output, so the document is rejected instead. A row
    that cannot fit beside the header stays whole in a group of its own.
    """
    if len(table) <= limit:
        return [table]
    lines = table.splitlines()
    header_count = 2 if len(lines) > 1 and _is_separator(lines[1]) else 1
    header = lines[:header_count]
    rows = lines[header_count:]
    if not rows:
        return [table]
    base = sum(len(line) + 1 for line in header)
    if base > limit // 2:
        raise ValueError("Table header exceeds the chunk budget and cannot be repeated per row")
    groups: list[list[str]] = []
    size = 0
    for row in rows:
        if groups and size + len(row) + 1 <= limit:
            groups[-1].append(row)
            size += len(row) + 1
        else:
            groups.append([row])
            size = base + len(row) + 1
    return ["\n".join([*header, *group]) for group in groups]


def _atoms(sentence: str) -> list[str]:
    """Whitespace tokens, with signs, currency marks and units kept on their number."""
    atoms: list[str] = []
    for token in sentence.split():
        previous = atoms[-1] if atoms else ""
        if previous and (
            _LEADING_MARK.match(previous)
            or (_TRAILING_UNIT.match(token) and any(c.isdigit() for c in previous))
        ):
            atoms[-1] = f"{atoms[-1]} {token}"
        else:
            atoms.append(token)
    return atoms


def _split_long(sentence: str, limit: int) -> list[str]:
    """Pack whole tokens into pieces of at most ``limit`` characters.

    A token longer than ``limit`` is kept whole in a piece of its own: cutting it could
    turn ``123456789`` into two different figures. The aggregate output budget bounds it.
    """
    pieces: list[str] = []
    current = ""
    for atom in _atoms(sentence):
        if current and len(current) + 1 + len(atom) > limit:
            pieces.append(current)
            current = atom
        else:
            current = f"{current} {atom}" if current else atom
    if current:
        pieces.append(current)
    return pieces


def _sentences(text: str, limit: int) -> list[str]:
    pieces: list[str] = []
    for sentence in _SENTENCE.split(text):
        if len(sentence) <= limit:
            pieces.append(sentence)
        else:
            pieces.extend(_split_long(sentence, limit))
    return pieces


def _header(breadcrumb: str, scale: str | None) -> str:
    return "\n".join(part for part in (breadcrumb, scale) if part)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _metadata(
    document: Document, role: str, breadcrumb: str, scale: str | None, parent_id: str | None
) -> dict[str, str]:
    clash = RESERVED_METADATA & set(document.metadata)
    if clash:
        raise ValueError("Document metadata uses keys reserved for hierarchical chunks")
    metadata = {**document.metadata, META_ROLE: role, META_PROFILE: HIERARCHICAL_PROFILE}
    if breadcrumb:
        metadata[META_BREADCRUMB] = _clip(breadcrumb, MAX_METADATA_VALUE_CHARS)
    if scale:
        metadata[META_SCALE] = scale
    if parent_id:
        metadata[META_PARENT] = parent_id
    return metadata


def _breadcrumb(path: Sequence[str], crumb: str = "") -> str:
    return " > ".join([*path, *([crumb] if crumb else [])])


def _pack_parents(blocks: list[_Block], limit: int) -> list[list[_Block]]:
    expanded: list[_Block] = []
    for block in blocks:
        if block.kind == "table" and len(block.text) > limit:
            expanded.extend(
                _Block("table", group, block.path, block.scale, block.crumb)
                for group in _table_groups(block.text, limit)
            )
        elif block.kind == "prose" and len(block.text) > limit:
            packed = _pack_sentences(_sentences(block.text, limit), limit)
            expanded.extend(_Block("prose", p, block.path, block.scale) for p in packed)
        else:
            expanded.append(block)
    groups: list[list[_Block]] = []
    size = 0
    for block in expanded:
        same = bool(groups) and (groups[-1][0].path, groups[-1][0].scale) == (
            block.path,
            block.scale,
        )
        if same and size + len(block.text) + 2 <= limit:
            groups[-1].append(block)
            size += len(block.text) + 2
        else:
            groups.append([block])
            size = len(block.text)
    return groups


def _pack_sentences(sentences: Sequence[str], limit: int) -> list[str]:
    packs: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            packs.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        packs.append(current)
    return packs


def _child_header(path: Sequence[str], crumb: str, unit: str | None, limit: int) -> tuple[str, str]:
    """``(full breadcrumb, evidence header)`` for a child: the section, then the unit line.

    The unit line is kept verbatim; only the breadcrumb may be shortened to fit.
    """
    full = _breadcrumb(path, crumb)
    return full, _header(_clip(full, max(40, limit // 3)), unit)


def _body_limit(header: str, limit: int) -> int:
    """Room left for the child body once its evidence header is counted."""
    return max(limit - len(header) - 2, limit // 2)


def chunk_hierarchical(
    document: Document, config: HierarchicalConfig | None = None
) -> HierarchicalChunks:
    """Deterministic parents and children; the same document always yields the same ids.

    Raises ``ValueError`` for a table whose header cannot be repeated within the chunk
    budget and when the rendered evidence exceeds the aggregate output budget.
    """
    config = config or HierarchicalConfig()
    blocks = _parse(document.text)
    if not blocks:
        raise ValueError("Document must contain non-whitespace evidence")
    parents: list[Chunk] = []
    children: list[Chunk] = []
    rendered = 0
    budget = MAX_OUTPUT_FACTOR * len(document.text) + MAX_OUTPUT_SLACK
    for ordinal, group in enumerate(_pack_parents(blocks, config.parent_chars)):
        first = group[0]
        breadcrumb = _breadcrumb(first.path)
        header = _header(breadcrumb, first.scale)
        body = "\n\n".join(block.text for block in group)
        text = f"{header}\n\n{body}" if header else body
        parent_id = _digest(document.tenant_id, document.id, "parent", str(ordinal), _digest(text))
        scale = _normalized_scale(first.scale)
        parent = Chunk(
            id=parent_id,
            document_id=document.id,
            tenant_id=document.tenant_id,
            title=document.title,
            text=text,
            parent_text=text,
            source=document.source,
            published_at=document.published_at,
            allowed_groups=document.allowed_groups,
            ordinal=ordinal,
            content_hash=_digest(text),
            metadata=_metadata(document, "parent", breadcrumb, scale, None),
            document_version=document.content_version,
        )
        parents.append(parent)
        rendered += len(text)
        for body_text, child_crumb, indexed in _child_units(group, config.child_chars):
            child_ordinal = len(children)
            crumb, child_header = _child_header(
                first.path, child_crumb, first.scale, config.child_chars
            )
            child_text = f"{child_header}\n\n{body_text}" if child_header else body_text
            rendered += len(child_text)
            index_text = "\n".join(
                part for part in (document.title, crumb, first.scale or "", indexed) if part
            )
            digest = _digest(child_text)
            children.append(
                Chunk(
                    id=_digest(
                        document.tenant_id,
                        document.id,
                        "child",
                        str(child_ordinal),
                        digest,
                        parent_id,
                    ),
                    document_id=document.id,
                    tenant_id=document.tenant_id,
                    title=document.title,
                    text=child_text,
                    parent_text=child_text,
                    source=document.source,
                    published_at=document.published_at,
                    allowed_groups=document.allowed_groups,
                    ordinal=child_ordinal,
                    content_hash=digest,
                    index_text=index_text,
                    metadata=_metadata(document, "child", crumb, scale, parent_id),
                    document_version=document.content_version,
                )
            )
        if rendered > budget or len(parents) + len(children) > MAX_CHUNKS:
            raise ValueError("Hierarchical chunking exceeds the aggregate output budget")
    return HierarchicalChunks(parents=parents, children=children)


def _child_units(group: list[_Block], limit: int) -> list[tuple[str, str, str]]:
    """``(body, table crumb, indexed body)`` for every child of one parent, in order.

    Each body is sized so that the evidence header (breadcrumb and verbatim unit line)
    added by the caller still fits ``limit``.
    """
    units: list[tuple[str, str, str]] = []
    buffer: list[tuple[str, str]] = []  # (separator, sentence)
    first = group[0]
    _, prose_header = _child_header(first.path, "", first.scale, limit)
    prose_limit = _body_limit(prose_header, limit)

    def flush() -> None:
        nonlocal buffer
        if buffer:
            text = "".join(f"{sep}{sentence}" for sep, sentence in buffer).lstrip()
            units.append((text, "", text))
            buffer = []

    for block in group:
        if block.kind == "table":
            flush()
            _, table_header = _child_header(block.path, block.crumb, block.scale, limit)
            for table in _table_groups(block.text, _body_limit(table_header, limit)):
                units.append((table, block.crumb, linearize_table(table)))
            continue
        for number, sentence in enumerate(_sentences(block.text, prose_limit)):
            separator = "\n\n" if number == 0 and buffer else " " if buffer else ""
            size = sum(len(sep) + len(sent) for sep, sent in buffer)
            if buffer and size + len(separator) + len(sentence) > prose_limit:
                flush()
                separator = ""
            buffer.append((separator, sentence))
    flush()
    return units


class ParentStore(Protocol):
    """Tenant-scoped parent lookup. Implementations raise on transport failure."""

    async def get_parents(
        self, tenant_id: str, parent_ids: Sequence[str]
    ) -> Mapping[str, Chunk]: ...


class InMemoryParentStore:
    def __init__(self, parents: Sequence[Chunk] = ()) -> None:
        self._parents: dict[tuple[str, str], Chunk] = {}
        for parent in parents:
            self.add(parent)

    def add(self, parent: Chunk) -> None:
        self._parents[(parent.tenant_id, parent.id)] = parent

    async def get_parents(self, tenant_id: str, parent_ids: Sequence[str]) -> Mapping[str, Chunk]:
        return {
            pid: self._parents[(tenant_id, pid)]
            for pid in parent_ids
            if (tenant_id, pid) in self._parents
        }


class UnauthorizedEvidenceError(RuntimeError):
    """A hit handed to the expander was not authorized for the principal."""


@dataclass(frozen=True)
class ExpansionBudget:
    """Hard output bounds. Characters are the unit; ``max_tokens`` is a 4 chars/token estimate."""

    max_hits: int = 5
    max_chars: int = 12_000
    max_parent_chars: int = 4_000
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_hits < 1 or self.max_chars < 1 or self.max_parent_chars < 1:
            raise ValueError("Invalid expansion budget")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("Invalid expansion budget")

    @property
    def char_limit(self) -> int:
        if self.max_tokens is None:
            return self.max_chars
        return min(self.max_chars, self.max_tokens * APPROX_CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ExpansionReport:
    """Counts only: never text, ids or payloads, so it is safe to log."""

    parents_expanded: int = 0
    children_kept: int = 0
    missing_parents: int = 0
    rejected_parents: int = 0
    deduplicated: int = 0
    truncated: int = 0
    over_budget: int = 0


@dataclass(frozen=True)
class Expansion:
    hits: list[Hit]
    report: ExpansionReport = field(default_factory=ExpansionReport)


@dataclass
class _Group:
    """Every distinct child hit that shares one parent, in hit order."""

    children: dict[str, Hit]
    parent_id: str | None


class ParentChildExpander:
    """Expand child hits to bounded, deduplicated, re-authorized parent contexts."""

    def __init__(self, store: ParentStore, budget: ExpansionBudget | None = None) -> None:
        self._store = store
        self._budget = budget or ExpansionBudget()

    async def expand(
        self, hits: Sequence[Hit], query: QueryRequest, principal: Principal
    ) -> Expansion:
        if len(hits) > MAX_EXPANSION_INPUT:
            raise ValueError("Too many hits to expand")
        for hit in hits:
            if not authorized(hit.chunk, principal, query):
                raise UnauthorizedEvidenceError("Expansion input contains unauthorized evidence")
        groups: dict[str, _Group] = {}
        duplicates = 0
        for hit in hits:
            parent_id = hit.chunk.metadata.get(META_PARENT)
            group = groups.setdefault(parent_id or hit.chunk.id, _Group({}, parent_id))
            existing = group.children.get(hit.chunk.id)
            if existing is None:
                group.children[hit.chunk.id] = hit
            else:
                duplicates += 1
                group.children[hit.chunk.id] = Hit(
                    chunk=existing.chunk, score=max(existing.score, hit.score)
                )
        wanted = sorted({g.parent_id for g in groups.values() if g.parent_id})
        parents = await self._store.get_parents(principal.tenant_id, wanted) if wanted else {}

        counts = dict.fromkeys(("expanded", "kept", "missing", "rejected", "truncated", "over"), 0)
        selected: list[Hit] = []
        seen: set[str] = set()
        remaining = self._budget.char_limit

        def take(chunk: Chunk, score: float, mode: str) -> bool:
            nonlocal remaining, duplicates
            if chunk.id in seen:
                duplicates += 1
            elif len(selected) >= self._budget.max_hits or len(chunk.text) > remaining:
                counts["over"] += 1
            else:
                seen.add(chunk.id)
                remaining -= len(chunk.text)
                counts[mode] += 1
                selected.append(Hit(chunk=chunk, score=score))
                return True
            return False

        for group in groups.values():
            pending = list(group.children.values())
            if group.parent_id is not None:
                parent = parents.get(group.parent_id)
                if parent is None:
                    counts["missing"] += 1
                elif not self._valid_parent(
                    parent, group.parent_id, pending[0].chunk, principal, query
                ):
                    counts["rejected"] += 1
                else:
                    limit = min(self._budget.max_parent_chars, remaining)
                    windowed = _window(parent, pending[0].chunk, limit)
                    if windowed is not None:
                        covered = [h for h in pending if _covers(windowed, h.chunk)]
                        score = max(h.score for h in covered)
                        if take(windowed, score, "expanded"):
                            # Children whose evidence the window holds add nothing to it.
                            duplicates += len(covered) - 1
                            if windowed.text != parent.text:
                                counts["truncated"] += 1
                            pending = [h for h in pending if h not in covered]
            # Children the parent could not supply (or every child without one) stand
            # alone, each with its own breadcrumb and unit line, under the same budgets.
            for hit in pending:
                take(hit.chunk, hit.score, "kept")
        return Expansion(
            hits=selected,
            report=ExpansionReport(
                parents_expanded=counts["expanded"],
                children_kept=counts["kept"],
                missing_parents=counts["missing"],
                rejected_parents=counts["rejected"],
                deduplicated=duplicates,
                truncated=counts["truncated"],
                over_budget=counts["over"],
            ),
        )

    @staticmethod
    def _valid_parent(
        parent: Chunk, parent_id: str, child: Chunk, principal: Principal, query: QueryRequest
    ) -> bool:
        return (
            parent.id == parent_id
            and parent.document_id == child.document_id
            and parent.tenant_id == child.tenant_id
            and parent.metadata.get(META_ROLE) == "parent"
            and authorized(parent, principal, query)
        )


def _body(chunk: Chunk) -> str:
    """The evidence after the breadcrumb and unit header a chunk carries."""
    has_header = chunk.metadata.get(META_BREADCRUMB) or chunk.metadata.get(META_SCALE)
    if has_header and chunk.metadata.get(META_ROLE) in {"parent", "child"}:
        _, separator, body = chunk.text.partition("\n\n")
        return body if separator else chunk.text
    return chunk.text


def _covers(parent: Chunk, child: Chunk) -> bool:
    """Whether the parent text holds the child's evidence: its table block or its prose."""
    body = _body(child)
    blocks = _body(parent).split("\n\n")
    if body.lstrip().startswith("|"):
        return _anchor(blocks, body) is not None
    return body in "\n\n".join(blocks)


def _window(parent: Chunk, child: Chunk, limit: int) -> Chunk | None:
    """The parent, or the header plus whole blocks around the child that fit ``limit``.

    Blocks are separated by blank lines and tables contain none, so a table is kept whole
    or dropped. ``None`` means not even the child's own block fits.
    """
    if len(parent.text) <= limit:
        return parent if _covers(parent, child) else None
    blocks = parent.text.split("\n\n")
    # The header block exists exactly when the parent carries a breadcrumb or unit scale.
    start = 1 if parent.metadata.get(META_BREADCRUMB) or parent.metadata.get(META_SCALE) else 0
    body = blocks[start:]
    anchor = _anchor(body, _body(child))
    if anchor is None:
        return None
    prefix = blocks[:start]
    size = sum(len(b) + 2 for b in prefix) + len(body[anchor])
    if size > limit:
        return None
    low = high = anchor
    while True:
        grew = False
        if high + 1 < len(body) and size + len(body[high + 1]) + 2 <= limit:
            high += 1
            size += len(body[high]) + 2
            grew = True
        if low > 0 and size + len(body[low - 1]) + 2 <= limit:
            low -= 1
            size += len(body[low]) + 2
            grew = True
        if not grew:
            break
    text = "\n\n".join([*prefix, *body[low : high + 1]])
    windowed = parent.model_copy(
        update={
            "text": text,
            "parent_text": text,
            "metadata": {**parent.metadata, META_TRUNCATED: "1"},
        }
    )
    # Never return a window that lacks the retrieved evidence.
    return windowed if _covers(windowed, child) else None


def _anchor(body: list[str], child_body: str) -> int | None:
    """Index of the block holding the child body: all its lines for a table, its first
    paragraph otherwise. ``None`` when no block matches, so the caller keeps the child."""
    lines = [line.strip() for line in child_body.splitlines() if line.strip()]
    if not lines:
        return None
    first = child_body.split("\n\n")[0].strip()
    for index, block in enumerate(body):
        if lines[0].startswith("|"):
            block_lines = {line.strip() for line in block.splitlines()}
            if all(line in block_lines for line in lines):
                return index
        elif first in block:
            return index
    return None
