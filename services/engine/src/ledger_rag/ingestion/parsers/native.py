"""Built-in, dependency-free parsers: HTML (SEC EDGAR), Markdown, CSV/TSV and plain text.

These are the high-precision fallback and the default for text-native formats. They
never guess: malformed bytes, ragged-beyond-repair tables and empty results raise
``ParseError`` rather than returning degraded text.
"""

import csv
import io
import re
from dataclasses import dataclass, field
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
from ledger_rag.ingestion.parsers.tables import is_value, merge_symbols, normalize_table

MAX_TABLE_CELLS = 200_000
MAX_ROWSPAN = 50
_SKIP = frozenset({"script", "style", "head", "noscript", "template"})
_BLOCKS = frozenset(
    {"p", "div", "li", "ul", "ol", "section", "article", "blockquote", "pre", "center",
     "header", "footer", "aside", "main", "form", "dl", "dd", "dt", "body", "html",
     "figure", "figcaption", "address", "fieldset"}
)  # fmt: skip
_HEADINGS = {f"h{n}": n for n in range(1, 7)}
# Inside a table cell these separate words; inline tags do not.
_SEPARATING = _BLOCKS | frozenset(_HEADINGS) | {"br", "table", "tr", "td", "th", "caption"}
_VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
     "source", "track", "wbr"}
)  # fmt: skip
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*display\s*:\s*none")
_PAGE_BREAK = re.compile(r"(?:page-)?break-(before|after)\s*:\s*(?:always|page)")
_PART = re.compile(r"^part\s+(?:i{1,3}|iv)\b\.?(?:\s|$)", re.IGNORECASE)
_ITEM = re.compile(r"^item\s+\d{1,2}[a-c]?\s*[.:\-–—]", re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}$|^[-–]\s*\d{1,4}\s*[-–]$", re.IGNORECASE)
_BARE_NUMBER = re.compile(r"^\d{1,4}$")
_BULLETS = frozenset("•◦▪▫‣●○■□·∙*-–—")
_LIST_MARKER = re.compile(r"^(?:\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)|(?:[a-z]|\d{1,2})[.)])$")
MAX_HEADING_CHARS = 200


def decode(data: bytes) -> str:
    """UTF-16/32 when a byte-order mark says so, else UTF-8, then Windows-1252."""
    encodings: tuple[str, ...] = ("utf-8-sig", "cp1252")
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encodings = ("utf-32",)
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            raise ParseError("Document contains NUL characters; save it as UTF-8 text")
        return text
    raise ParseError("Document is not UTF-8, UTF-16 with a byte-order mark or Windows-1252 text")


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


@dataclass
class _TableState:
    """One open ``<table>``; nested tables stack."""

    page: int
    grid: list[list[str]] = field(default_factory=list)
    header_flags: list[bool] = field(default_factory=list)
    spans: dict[int, list[Any]] = field(default_factory=dict)  # column -> [rows left, text]
    in_thead: bool = False
    row: list[str] | None = None
    row_th: bool = False  # the row has a filled <th>
    row_td: bool = False  # the row has a filled <td>
    cell: _Cell | None = None
    caption_parts: list[str] | None = None
    caption: str = ""
    layout: bool = False  # holds a nested data table, so its own rows are prose


def _is_marker(text: str) -> bool:
    return text in _BULLETS or _LIST_MARKER.fullmatch(text) is not None


def _is_prose(grid: list[list[str]]) -> bool:
    """Layout tables: a single row, one text cell per row, or a bulleted/numbered list."""
    rows = [[c for c in row if c] for row in grid if any(row)]
    if len(rows) < 2 or max(len(r) for r in rows) <= 1:
        return True
    return all(len(r) <= 2 and _is_marker(r[0]) for r in rows)


class _HTMLBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.raw: list[RawBlock] = []
        self.title = ""
        self.page = 1
        self.warnings: list[str] = []
        self._skip = 0
        self._hidden: list[Any] | None = None  # [tag, open count] of a hidden element
        self._break_after: list[list[Any]] = []  # [tag, open count] awaiting its end tag
        self._break_mark = -1  # len(raw) at the last page break
        self._bare = -1  # index of the last bare-number paragraph
        self._buffer: list[str] = []
        self._heading: int | None = None
        self._in_title = False
        self._in_head = False
        self._tables: list[_TableState] = []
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
        if joined:
            self._paragraph(joined)

    def _paragraph(self, text: str) -> None:
        level = sec_heading_level(text)
        if level is not None:
            self.raw.append(RawBlock("heading", text, level, self.page))
            return
        if _PAGE_NUMBER.fullmatch(text) and self.raw and self.raw[-1].kind != "heading":
            # "Page 12" and "- 12 -" are footers anywhere; a bare number only when it
            # sits next to a page break, otherwise it may be a value.
            if not _BARE_NUMBER.fullmatch(text) or len(self.raw) == self._break_mark:
                return
            self._bare = len(self.raw)
        self.raw.append(RawBlock("paragraph", text, 0, self.page))

    def _page_break(self) -> None:
        if not self._tables:
            self._flush()
            if self.raw and self._bare == len(self.raw) - 1:
                self.raw.pop()
            self._break_mark = len(self.raw)
        self.page += 1

    def _text(self, data: str) -> None:
        table = self._tables[-1] if self._tables else None
        if table is not None and table.cell is not None:
            table.cell.parts.append(data)
        elif table is not None and table.caption_parts is not None:
            table.caption_parts.append(data)
        else:
            self._buffer.append(data)

    # -- tag handling --------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {k: v or "" for k, v in attrs}
        if self._hidden is not None:
            if tag == self._hidden[0]:
                self._hidden[1] += 1
            return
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
        if tag == "ix:header" or "hidden" in values or _HIDDEN_STYLE.search(style):
            if tag not in _VOID:
                self._hidden = [tag, 1]
            return
        for pending in self._break_after:
            pending[1] += pending[0] == tag
        breaks = set(_PAGE_BREAK.findall(style))
        if tag == "hr" and "page-break" in style:
            self._page_break()
            return
        if "before" in breaks:
            self._page_break()
        if "after" in breaks:
            if tag in _VOID:
                self._page_break()
            else:
                self._break_after.append([tag, 1])
        if tag == "table":
            self._start_table()
        elif self._tables:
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

    def handle_endtag(self, tag: str) -> None:
        if self._hidden is not None:
            if tag == self._hidden[0]:
                self._hidden[1] -= 1
                if not self._hidden[1]:
                    self._hidden = None
            return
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
        if tag == "table" and self._tables:
            self._end_table()
        elif self._tables:
            self._table_end(tag)
        elif tag in _HEADINGS:
            self._flush()
            self._heading = None
        elif tag in _BLOCKS:
            self._flush()
        for pending in [p for p in self._break_after if p[0] == tag]:
            pending[1] -= 1
            if not pending[1]:
                self._break_after.remove(pending)
                self._page_break()

    # -- tables --------------------------------------------------------------------

    def _start_table(self) -> None:
        if not self._tables:
            self._flush()
            self._cells = 0
        else:
            self._separate()
        self._tables.append(_TableState(self.page))

    def _separate(self) -> None:
        table = self._tables[-1]
        if table.cell is not None:
            table.cell.parts.append(" ")
        elif table.caption_parts is not None:
            table.caption_parts.append(" ")

    def _table_tag(self, tag: str, values: dict[str, str]) -> None:
        table = self._tables[-1]
        if tag == "thead":
            table.in_thead = True
        elif tag == "caption":
            table.caption_parts = []
        elif tag == "tr":
            self._open_row()
        elif tag in {"td", "th"}:
            self._close_cell()  # end tags of cells and rows are optional in HTML
            if table.row is None:
                self._open_row()
            span = values.get("colspan", "1")
            colspan = min(int(span), 50) if span.isdigit() and int(span) > 0 else 1
            rows = values.get("rowspan", "1")
            rowspan = min(int(rows), MAX_ROWSPAN) if rows.isdigit() and int(rows) > 0 else 1
            table.cell = _Cell(tag == "th", colspan, rowspan)
            self._count_cells(colspan)
        elif tag in _SEPARATING:
            self._separate()

    def _table_end(self, tag: str) -> None:
        table = self._tables[-1]
        if tag == "thead":
            self._close_row()
            table.in_thead = False
        elif tag == "caption":
            self._close_caption()
        elif tag in {"td", "th"}:
            self._close_cell()
        elif tag in {"tr", "tbody", "tfoot"}:
            self._close_row()
        elif tag in _SEPARATING:
            self._separate()

    def _open_row(self) -> None:
        self._close_row()
        self._close_caption()
        table = self._tables[-1]
        table.row, table.row_th, table.row_td = [], False, False
        self._fill_spans(table.row)

    def _close_caption(self) -> None:
        table = self._tables[-1]
        if table.caption_parts is not None:
            table.caption = clean("".join(table.caption_parts))
            table.caption_parts = None

    def _close_cell(self) -> None:
        table = self._tables[-1]
        cell, row = table.cell, table.row
        if cell is None or row is None:
            return
        text = clean("".join(cell.parts))
        # A spanning label (a header over several columns) applies to each column.
        fill = text if row and not is_value(text) else ""
        column = len(row)
        row.append(text)
        row.extend([fill] * (cell.colspan - 1))
        if cell.rowspan > 1:
            # Labels propagate down the spanned rows; a number is never repeated.
            carried = "" if is_value(text) else text
            for offset in range(cell.colspan):
                table.spans[column + offset] = [cell.rowspan - 1, carried]
        self._fill_spans(row)
        if text:
            table.row_th = table.row_th or cell.header
            table.row_td = table.row_td or not cell.header
        table.cell = None

    def _close_row(self) -> None:
        self._close_cell()
        table = self._tables[-1]
        if table.row is None:
            return
        self._fill_spans(table.row, through=max(table.spans, default=-1))
        table.grid.append(table.row)
        # A row of <th> only is a header; a <th> beside data cells is a row label.
        table.header_flags.append(table.in_thead or (table.row_th and not table.row_td))
        table.row = None

    def _count_cells(self, count: int) -> None:
        self._cells += count
        if self._cells > MAX_TABLE_CELLS:
            raise ParseError("HTML table is too large")

    def _fill_spans(self, row: list[str], *, through: int = -1) -> None:
        """Place the values of cells spanning down into ``row`` at their columns.

        Fills every column up to ``through`` (padding with empty text) and any span
        starting exactly at the next free column, so later cells keep their column.
        """
        spans = self._tables[-1].spans
        while spans and (len(row) in spans or len(row) <= through):
            column = len(row)
            held = spans.get(column)
            if held is None:
                row.append("")
            else:
                row.append(held[1])
                held[0] -= 1
                if held[0] <= 0:
                    del spans[column]
            self._count_cells(1)

    def _end_table(self) -> None:
        self._close_row()
        self._close_caption()
        table = self._tables.pop()
        prose = table.layout or _is_prose(table.grid)
        if self._tables:
            parent = self._tables[-1]
            if prose and not table.layout:
                # Formatting inside a cell (or a list): its text belongs to that cell.
                words = [table.caption, *(c for row in table.grid for c in merge_symbols(row))]
                text = " " + " ".join(w for w in words if w) + " "
                if parent.cell is not None:
                    parent.cell.parts.append(text)
                else:
                    self._buffer.append(text)
                return
            for outer in self._tables:
                self._spill(outer)
        if prose:
            self._emit_prose(table.grid, table.caption, table.page)
            return
        leading = 0
        for flag in table.header_flags:
            if not flag:
                break
            leading += 1
        normalized = normalize_table(table.grid, header_rows=leading or None)
        if normalized is not None:
            self.raw.append(
                RawBlock("table", page=table.page, table=normalized, caption=table.caption or None)
            )

    def _spill(self, table: _TableState) -> None:
        """Emit what an outer table holds so far as prose, keeping document order."""
        rows = list(table.grid)
        if table.row is not None:
            current = list(table.row)
            if table.cell is not None:
                current.append(clean("".join(table.cell.parts)))
                table.cell.parts = []
            rows.append(current)
            table.row = []
        self._emit_prose(rows, table.caption, self.page)
        table.grid, table.header_flags, table.caption, table.layout = [], [], "", True

    def _emit_prose(self, grid: list[list[str]], caption: str, page: int) -> None:
        if caption:
            self.raw.append(RawBlock("paragraph", caption, 0, page))
        for row in grid:
            cells: list[str] = []
            for cell in merge_symbols(row):
                # A colspan repeats its label; keep one copy. Equal numbers both stay.
                if cell and (not cells or cell != cells[-1] or is_value(cell)):
                    cells.append(cell)
            if not cells:
                continue
            if len(cells) > 1 and cells[0] in _BULLETS:
                cells[0] = "-"
            text = " ".join(cells)
            level = sec_heading_level(text)
            self.raw.append(
                RawBlock("heading", text, level, page)
                if level is not None
                else RawBlock("paragraph", text, 0, page)
            )

    def handle_data(self, data: str) -> None:
        if self._hidden is not None:
            return
        if self._in_title and not self._skip:
            self.title += data
        elif not self._skip and not self._in_head:
            self._text(data)

    def finish(self) -> None:
        self.close()
        if self._hidden is not None:
            raise ParseError("HTML has an unclosed hidden element; its extent is unknown")
        while self._tables:
            self._end_table()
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


_DELIMITERS = (",", ";", "\t", "|")
SNIFF_ROWS = 100


def _sniff(text: str, delimiter: str) -> list[list[str]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    rows: list[list[str]] = []
    try:
        for row in reader:
            if any(c.strip() for c in row):
                rows.append(row)
                if len(rows) == SNIFF_ROWS:
                    break
    except csv.Error:
        return []
    return rows


def _delimiter(text: str, fmt: str) -> str:
    """The one delimiter that gives every sampled row the header's columns.

    TSV is always tab. A file that fits none keeps its default so the row check names the
    bad row; one that could be read two ways, or only as one mixed column, is rejected.
    """
    candidates = ("\t",) if fmt == "tsv" else _DELIMITERS
    sampled = {d: _sniff(text, d) for d in candidates}
    split = [d for d, rows in sampled.items() if rows and len(rows[0]) > 1]
    regular = [d for d in split if len({len(r) for r in sampled[d]}) == 1]
    if len(regular) > 1:
        # Keep the reading whose column names do not contain another candidate.
        regular = [
            d for d in regular if not any(o in c for c in sampled[d][0] for o in regular if o != d)
        ]
        if len(regular) != 1:
            raise ParseError("CSV delimiter is ambiguous; quote the fields or use TSV")
    if regular:
        return regular[0]
    if split:
        return split[0]
    header = next((line for line in text.splitlines() if line.strip()), "")
    if any(d in header for d in _DELIMITERS if d != candidates[0]) and '"' not in header:
        raise ParseError("CSV/TSV delimiter not recognised: the header reads as one column")
    return candidates[0]


def parse_delimited(
    data: bytes, *, fmt: str, filename: str, name: str = "native"
) -> ParsedDocument:
    text = decode(data)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=_delimiter(text, fmt), strict=True)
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
_COLUMN_GAP = re.compile(r"\S(?: {2,}|\t)\s*[($€£¥-]*\d")  # a gap before a numeric column


def _is_fixed_width(lines: list[str]) -> bool:
    aligned = sum(1 for line in lines if _COLUMN_GAP.search(line))
    return aligned >= 2 and aligned * 2 >= len(lines)


def parse_text(data: bytes, *, name: str = "native") -> ParsedDocument:
    raw: list[RawBlock] = []
    for chunk in _SEPARATORS.split(decode(data).replace("\r\n", "\n").replace("\f", "\n\n")):
        lines = [line.rstrip() for line in chunk.split("\n") if line.strip()]
        if _is_fixed_width(lines):  # keep columns readable instead of one run of numbers
            raw.append(RawBlock("paragraph", "\n".join(lines), 0, 1))
            continue
        text = " ".join(clean(line) for line in lines).strip()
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
