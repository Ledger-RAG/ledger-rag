"""Built-in, dependency-free parsers: HTML (SEC EDGAR), Markdown, CSV/TSV and plain text.

These are the high-precision fallback and the default for text-native formats. They
never guess: malformed bytes, ragged-beyond-repair tables and empty results raise
``ParseError`` rather than returning degraded text.
"""

import csv
import io
import re
from html.parser import HTMLParser
from typing import Any

from ledger_rag.ingestion.parsers.base import ParseError
from ledger_rag.ingestion.parsers.model import (
    Assembler,
    ParsedDocument,
    RawBlock,
    Table,
    clean,
)
from ledger_rag.ingestion.parsers.tables import is_value, normalize_table

MAX_TABLE_CELLS = 200_000
MAX_ROWSPAN = 50
_SKIP = frozenset({"script", "style", "head", "noscript", "template"})
_BLOCKS = frozenset(
    {"p", "div", "li", "ul", "ol", "section", "article", "blockquote", "pre", "center",
     "header", "footer", "aside", "main", "form", "tr_", "dl", "dd", "dt", "body", "html",
     "figure", "figcaption", "address", "fieldset"}
)  # fmt: skip
_HEADINGS = {f"h{n}": n for n in range(1, 7)}
_PAGE_BREAK = re.compile(
    r"page-break-(?:before|after)\s*:\s*(?:always|page)|break-(?:before|after)\s*:\s*page"
)
_PART = re.compile(r"^part\s+(?:i{1,3}|iv)\b\.?(?:\s|$)", re.IGNORECASE)
_ITEM = re.compile(r"^item\s+\d{1,2}[a-c]?\s*[.:\-–—]", re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}$|^[-–]\s*\d{1,4}\s*[-–]$", re.IGNORECASE)
MAX_HEADING_CHARS = 200


def decode(data: bytes) -> str:
    """UTF-8 (with BOM) first, then Windows-1252, the two encodings EDGAR serves."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ParseError("Document is not UTF-8 or Windows-1252 text")


def sec_heading_level(text: str) -> int | None:
    """Level of a SEC form structure line (``PART II``, ``Item 7. ...``), else ``None``."""
    if len(text) > MAX_HEADING_CHARS:
        return None
    if _PART.match(text):
        return 1
    if _ITEM.match(text):
        return 2
    return None


class _Cell:
    def __init__(self, header: bool, colspan: int, rowspan: int = 1) -> None:
        self.header = header
        self.colspan = colspan
        self.rowspan = rowspan
        self.parts: list[str] = []


class _HTMLBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.raw: list[RawBlock] = []
        self.title = ""
        self.page = 1
        self.warnings: list[str] = []
        self._skip = 0
        self._buffer: list[str] = []
        self._heading: int | None = None
        self._in_title = False
        self._in_head = False
        self._spans: dict[int, list[Any]] = {}  # column -> [rows left, propagated text]
        self._table_depth = 0
        self._grid: list[list[str]] = []
        self._header_flags: list[bool] = []
        self._in_thead = False
        self._row: list[str] | None = None
        self._row_header = False
        self._cell: _Cell | None = None
        self._caption: list[str] | None = None
        self._table_caption = ""
        self._cells = 0

    # -- paragraph flow ------------------------------------------------------------

    def _flush(self) -> None:
        text = "".join(self._buffer)
        self._buffer = []
        if self._heading is not None:
            self.raw.append(RawBlock("heading", text, self._heading, self.page))
            return
        lines = [clean(line) for line in text.split("\n")]
        joined = " ".join(line for line in lines if line)
        if not joined:
            return
        level = sec_heading_level(joined)
        if level is not None:
            self.raw.append(RawBlock("heading", joined, level, self.page))
        elif _PAGE_NUMBER.fullmatch(joined) and self.raw and self.raw[-1].kind != "heading":
            # A bare page number or running footer: not evidence. It still marks the page.
            return
        else:
            self.raw.append(RawBlock("paragraph", joined, 0, self.page))

    def _text(self, data: str) -> None:
        if self._cell is not None:
            self._cell.parts.append(data)
        elif self._caption is not None:
            self._caption.append(data)
        else:
            self._buffer.append(data)

    # -- tag handling --------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {k: v or "" for k, v in attrs}
        if tag in _SKIP:
            if tag == "head":
                self._in_head = True
            else:
                self._skip += 1
            return
        if tag == "body":
            self._in_head = False  # a document with an unclosed <head> still has a body
        if tag == "title":
            self._in_title = True
        if self._skip:
            return
        style = values.get("style", "").lower()
        if _PAGE_BREAK.search(style) or (tag == "hr" and "page-break" in style):
            self._flush()
            self.page += 1
            return
        if tag == "table":
            if self._table_depth == 0:
                self._flush()
                self._grid, self._header_flags, self._table_caption = [], [], ""
                self._cells = 0
                self._spans = {}
            self._table_depth += 1
        elif self._table_depth:
            self._table_tag(tag, values)
        elif tag in _HEADINGS:
            self._flush()
            self._heading = _HEADINGS[tag]
        elif tag == "br":
            self._buffer.append("\n")
        elif tag in _BLOCKS:
            self._flush()
            if tag == "li":
                self._buffer.append("- ")

    def _table_tag(self, tag: str, values: dict[str, str]) -> None:
        nested = self._table_depth > 1
        if tag == "thead":
            self._in_thead = True
        elif tag == "caption" and not nested:
            self._caption = []
        elif tag == "tr" and not nested:
            self._row, self._row_header = [], self._in_thead
            self._fill_spans(self._row)
        elif tag in {"td", "th"} and self._row is not None and not nested:
            span = values.get("colspan", "1")
            colspan = min(int(span), 50) if span.isdigit() and int(span) > 0 else 1
            rows = values.get("rowspan", "1")
            rowspan = min(int(rows), MAX_ROWSPAN) if rows.isdigit() and int(rows) > 0 else 1
            self._cell = _Cell(tag == "th", colspan, rowspan)
            self._count_cells(colspan)
        elif tag == "br" and self._cell is not None:
            self._cell.parts.append(" ")

    def _count_cells(self, count: int) -> None:
        self._cells += count
        if self._cells > MAX_TABLE_CELLS:
            raise ParseError("HTML table is too large")

    def _fill_spans(self, row: list[str], *, through: int = -1) -> None:
        """Place the values of cells spanning down into ``row`` at their columns.

        Fills every column up to ``through`` (padding with empty text) and any span
        starting exactly at the next free column, so later cells keep their column.
        """
        while self._spans and (len(row) in self._spans or len(row) <= through):
            column = len(row)
            held = self._spans.get(column)
            if held is None:
                row.append("")
            else:
                row.append(held[1])
                held[0] -= 1
                if held[0] <= 0:
                    del self._spans[column]
            self._count_cells(1)

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            if tag == "head":
                self._in_head = False
            elif self._skip:
                self._skip -= 1
            return
        if tag == "title":
            self._in_title = False
        if self._skip:
            return
        if tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0:
                self._finish_table()
        elif self._table_depth:
            self._table_end(tag)
        elif tag in _HEADINGS:
            self._flush()
            self._heading = None
        elif tag in _BLOCKS:
            self._flush()

    def _table_end(self, tag: str) -> None:
        if self._table_depth > 1:
            return
        if tag == "thead":
            self._in_thead = False
        elif tag == "caption" and self._caption is not None:
            self._table_caption = clean("".join(self._caption))
            self._caption = None
        elif tag in {"td", "th"} and self._cell is not None and self._row is not None:
            cell = self._cell
            text = clean("".join(cell.parts))
            # A spanning label (a header over several columns) applies to each column.
            fill = text if self._row and not is_value(text) else ""
            column = len(self._row)
            self._row.append(text)
            self._row.extend([fill] * (cell.colspan - 1))
            if cell.rowspan > 1:
                # Labels propagate down the spanned rows; a number is never repeated.
                carried = "" if is_value(text) else text
                for offset in range(cell.colspan):
                    self._spans[column + offset] = [cell.rowspan - 1, carried]
            self._fill_spans(self._row)
            self._row_header = self._row_header or cell.header
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._fill_spans(self._row, through=max(self._spans, default=-1))
            self._grid.append(self._row)
            self._header_flags.append(self._row_header)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._in_title and not self._skip:
            self.title += data
        elif not self._skip and not self._in_head:
            self._text(data)

    def _finish_table(self) -> None:
        grid, flags = self._grid, self._header_flags
        widths = [sum(1 for c in row if c) for row in grid]
        if not any(widths):
            return
        if max(widths) <= 1:  # layout table: one text cell per row is prose, not data
            for row in grid:
                text = " ".join(c for c in row if c)
                if text:
                    level = sec_heading_level(clean(text))
                    self.raw.append(
                        RawBlock("heading", text, level, self.page)
                        if level is not None
                        else RawBlock("paragraph", text, 0, self.page)
                    )
            return
        leading = 0
        for flag in flags:
            if not flag:
                break
            leading += 1
        table = normalize_table(grid, header_rows=leading or None)
        if table is not None:
            self.raw.append(
                RawBlock("table", page=self.page, table=table, caption=self._table_caption or None)
            )

    def finish(self) -> None:
        self.close()
        self._flush()


def parse_html(data: bytes, *, name: str = "native") -> ParsedDocument:
    parser = _HTMLBlocks()
    parser.feed(decode(data))
    parser.finish()
    if not parser.raw:
        raise ParseError("HTML contains no text")
    assembler = Assembler(name, "html", parser.title, parser.warnings)
    return assembler.assemble(parser.raw)


# -- Markdown ----------------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")


def _split_row(line: str) -> list[str]:
    body = line.strip().removeprefix("|")
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", body)]


def parse_markdown(data: bytes, *, name: str = "native") -> ParsedDocument:
    lines = decode(data).splitlines()
    raw: list[RawBlock] = []
    paragraph: list[str] = []
    fence: list[str] | None = None
    page = 1

    def flush() -> None:
        if paragraph:
            raw.append(RawBlock("paragraph", "\n".join(paragraph).strip(), 0, page))
            paragraph.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        if fence is not None:
            fence.append(line)
            if _MD_FENCE.match(line):
                raw.append(RawBlock("paragraph", "\n".join(fence), 0, page))
                fence = None
            index += 1
            continue
        if _MD_FENCE.match(line):
            flush()
            fence = [line]
        elif not line.strip():
            flush()
        elif match := _MD_HEADING.match(line):
            flush()
            raw.append(RawBlock("heading", match[2], len(match[1]), page))
        elif (
            line.lstrip().startswith("|")
            and index + 1 < len(lines)
            and _MD_SEPARATOR.match(lines[index + 1])
        ):
            flush()
            header = _split_row(line)
            index += 2
            grid = [header]
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                grid.append(_split_row(lines[index]))
                index += 1
            width = len(header)
            if any(len(r) > width for r in grid):
                raise ParseError("Markdown table has rows wider than its header")
            raw.append(
                RawBlock(
                    "table",
                    page=page,
                    table=Table(
                        header=tuple(header),
                        rows=tuple(tuple(r + [""] * (width - len(r))) for r in grid[1:]),
                    ),
                )
            )
            continue
        else:
            paragraph.append(line)
        index += 1
    if fence is not None:
        raise ParseError("Markdown has an unterminated code fence")
    flush()
    if not raw:
        raise ParseError("Markdown contains no text")
    return Assembler(name, "markdown").assemble(raw)


# -- CSV / TSV ---------------------------------------------------------------------


def parse_delimited(
    data: bytes, *, fmt: str, filename: str, name: str = "native"
) -> ParsedDocument:
    delimiter = "\t" if fmt == "tsv" else ","
    reader = csv.reader(io.StringIO(decode(data), newline=""), delimiter=delimiter, strict=True)
    rows: list[list[str]] = []
    cells = 0
    try:
        for row in reader:
            if not any(c.strip() for c in row):
                continue
            cells += len(row)
            if cells > MAX_TABLE_CELLS:
                raise ParseError("CSV/TSV table is too large")
            rows.append([clean(c) for c in row])
    except csv.Error:
        raise ParseError("Malformed CSV/TSV") from None
    if len(rows) < 2:
        raise ParseError("CSV/TSV needs a header row and at least one data row")
    header = rows[0]
    if any(not h for h in header):
        raise ParseError("CSV/TSV header has an empty column name")
    if len({h.lower() for h in header}) != len(header):
        raise ParseError("CSV/TSV header has duplicate column names")
    for number, row in enumerate(rows[1:], 2):
        if len(row) != len(header):
            raise ParseError(f"CSV/TSV row {number} has {len(row)} cells, expected {len(header)}")
    stem = filename.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    table = Table(header=tuple(header), rows=tuple(tuple(r) for r in rows[1:]))
    return Assembler(name, fmt, stem).assemble([RawBlock("table", table=table)])


# -- Plain text --------------------------------------------------------------------

_SEPARATORS = re.compile(r"\n\s*\n")


def parse_text(data: bytes, *, name: str = "native") -> ParsedDocument:
    raw: list[RawBlock] = []
    for chunk in _SEPARATORS.split(decode(data).replace("\r\n", "\n").replace("\f", "\n\n")):
        text = " ".join(clean(line) for line in chunk.split("\n")).strip()
        if not text:
            continue
        level = sec_heading_level(text)
        raw.append(
            RawBlock("heading", text, level, 1) if level else RawBlock("paragraph", text, 0, 1)
        )
    if not raw:
        raise ParseError("Text contains no content")
    return Assembler(name, "text").assemble(raw)


class NativeParser:
    """HTML (incl. SEC EDGAR), Markdown, CSV, TSV and plain text, with no dependencies."""

    name = "native"
    formats = frozenset({"html", "markdown", "csv", "tsv", "text"})

    def supports(self, fmt: str) -> bool:
        return fmt in self.formats

    def parse(self, data: bytes, *, fmt: str, filename: str) -> ParsedDocument:
        if fmt == "html":
            return parse_html(data, name=self.name)
        if fmt == "markdown":
            return parse_markdown(data, name=self.name)
        if fmt in {"csv", "tsv"}:
            return parse_delimited(data, fmt=fmt, filename=filename, name=self.name)
        if fmt == "text":
            return parse_text(data, name=self.name)
        raise ParseError(f"Native parser does not support {fmt!r}")
