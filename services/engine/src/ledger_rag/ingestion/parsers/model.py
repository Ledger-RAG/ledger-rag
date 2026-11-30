"""Normalized parse output shared by every parser.

A ``ParsedDocument`` is an ordered list of blocks (headings, paragraphs, tables), each
with its section path, page number and the character span it occupies in the rendered
text. ``ParsedDocument.text`` is Markdown the chunker already understands: headings as
``#`` lines, tables as pipe tables with the header row kept on top, blank-line
separated blocks. Spans make every chunk traceable back to pages and sections.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ledger_rag.ingestion.context import table_caption

BlockKind = Literal["heading", "paragraph", "table"]
MAX_HEADING_LEVEL = 6
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Collapse all whitespace (including non-breaking spaces) to single spaces."""
    return _SPACE.sub(" ", text.replace("\xa0", " ")).strip()


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Span(_Frozen):
    """Half-open character range ``[start, end)`` in ``ParsedDocument.text``."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)


class Table(_Frozen):
    """A rectangular table; ``header`` is one flattened row (cells may be empty)."""

    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str | None = None

    def to_markdown(self) -> str:
        width = len(self.header)
        lines = [_row(self.header), "| " + " | ".join("---" for _ in range(width)) + " |"]
        lines.extend(_row(row + ("",) * (width - len(row))) for row in self.rows)
        return "\n".join(lines)


def _row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(clean(c).replace("|", "\\|") for c in cells) + " |"


class Block(_Frozen):
    kind: BlockKind
    text: str
    level: int = 0
    section: tuple[str, ...] = ()
    page: int | None = None
    table: Table | None = None
    span: Span


class ParsedDocument(_Frozen):
    title: str
    parser: str
    format: str
    text: str
    blocks: tuple[Block, ...]
    warnings: tuple[str, ...] = ()

    @property
    def pages(self) -> tuple[int, ...]:
        return tuple(sorted({b.page for b in self.blocks if b.page is not None}))

    @property
    def tables(self) -> tuple[Table, ...]:
        return tuple(b.table for b in self.blocks if b.table is not None)

    def locate(self, start: int, end: int) -> tuple[Block, ...]:
        """Blocks overlapping ``[start, end)``: the provenance of a chunk or citation."""
        return tuple(b for b in self.blocks if b.span.start < end and start < b.span.end)

    def provenance(self, start: int, end: int) -> dict[str, list[int] | list[str]]:
        """Pages and section paths covered by ``[start, end)``."""
        blocks = self.locate(start, end)
        sections = list(dict.fromkeys(" > ".join(b.section) for b in blocks if b.section))
        return {
            "pages": sorted({b.page for b in blocks if b.page is not None}),
            "sections": sections,
        }


@dataclass
class RawBlock:
    """A parser's output before section paths, spans and rendering are assigned."""

    kind: BlockKind
    text: str = ""
    level: int = 0
    page: int | None = None
    table: Table | None = None
    caption: str | None = None  # explicit table caption (e.g. from the source format)


@dataclass
class Assembler:
    """Turns ``RawBlock`` s into a ``ParsedDocument`` with sections, spans and rendering."""

    parser: str
    format: str
    title: str = ""
    warnings: list[str] = field(default_factory=list)

    def assemble(self, raw: list[RawBlock]) -> ParsedDocument:
        stack: list[tuple[int, str]] = []
        parts: list[tuple[RawBlock, str, tuple[str, ...]]] = []
        for block in raw:
            if block.kind == "heading":
                text = clean(block.text)
                if not text:
                    continue
                level = min(max(block.level, 1), MAX_HEADING_LEVEL)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                block = RawBlock("heading", text, level, block.page)
                parts.append((block, "#" * level + " " + text, tuple(t for _, t in stack)))
            elif block.kind == "paragraph":
                text = block.text.strip()
                if text:
                    block = RawBlock("paragraph", text, 0, block.page)
                    parts.append((block, text, tuple(t for _, t in stack)))
            elif block.table is not None:
                section = tuple(t for _, t in stack)
                previous = parts[-1] if parts else None
                introduced = (
                    previous is not None
                    and previous[0].kind == "paragraph"
                    and table_caption(previous[1]) is not None
                    and not block.caption
                )
                markdown = block.table.to_markdown()
                if not introduced:
                    markdown = _context_line(block, section) + markdown
                parts.append((block, markdown, section))
        text_parts: list[str] = []
        blocks: list[Block] = []
        cursor = 0
        for block, rendered, section in parts:
            if text_parts:
                cursor += 2  # the "\n\n" separator
            table = block.table
            if table is not None and block.caption:
                table = table.model_copy(update={"caption": clean(block.caption)})
            blocks.append(
                Block(
                    kind=block.kind,
                    text=block.text if block.kind != "table" else rendered,
                    level=block.level,
                    section=section,
                    page=block.page,
                    table=table,
                    span=Span(start=cursor, end=cursor + len(rendered)),
                )
            )
            text_parts.append(rendered)
            cursor += len(rendered)
        title = clean(self.title) or next((b.text for b in blocks if b.kind == "heading"), "")
        return ParsedDocument(
            title=title,
            parser=self.parser,
            format=self.format,
            text="\n\n".join(text_parts),
            blocks=tuple(blocks),
            warnings=tuple(self.warnings),
        )


def _context_line(block: RawBlock, section: tuple[str, ...]) -> str:
    """``Label (Section: A > B; page N):`` so a table keeps its place when chunked alone."""
    context = []
    if section:
        context.append("Section: " + " > ".join(section))
    if block.page is not None:
        context.append(f"page {block.page}")
    if not context and not block.caption:
        return ""
    label = clean(block.caption or "Table").rstrip(":")
    suffix = f" ({'; '.join(context)})" if context else ""
    return f"{label}{suffix}:\n"
