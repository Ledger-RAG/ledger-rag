"""Optional IBM Docling adapter for layout-aware PDF, DOCX, PPTX and XLSX parsing.

Docling pulls in PyTorch and downloads layout/table-structure model weights, so it is
never imported at module load: ``DoclingParser`` imports it on first use and raises
``ParserUnavailableError`` (install the ``docling`` extra) when absent. There is no
fallback to a lesser parser for formats only Docling can read.
"""

import importlib
import tempfile
from pathlib import Path
from typing import Any

from ledger_rag.ingestion.parsers.base import ParseError, ParserUnavailableError
from ledger_rag.ingestion.parsers.model import (
    Assembler,
    ParsedDocument,
    RawBlock,
    Table,
    clean,
)
from ledger_rag.ingestion.parsers.tables import normalize_table

_SUFFIX = {"pdf": ".pdf", "docx": ".docx", "pptx": ".pptx", "xlsx": ".xlsx", "html": ".html"}
_SKIPPED_LABELS = frozenset({"page_header", "page_footer"})


def _label(item: Any) -> str:
    label = getattr(item, "label", "")
    return str(getattr(label, "value", label))


def _page(item: Any) -> int | None:
    provenance = getattr(item, "prov", None) or []
    return int(provenance[0].page_no) if provenance else None


def _table(item: Any, document: Any, caption: str | None) -> Table | None:
    cells = item.data.table_cells
    if not cells:
        return None
    rows, columns = int(item.data.num_rows), int(item.data.num_cols)
    grid = [[""] * columns for _ in range(rows)]
    # Docling may flag only the lower header row, leaving a spanning label above it unflagged.
    header_rows = max(
        (int(c.end_row_offset_idx) for c in cells if getattr(c, "column_header", False)),
        default=0,
    )
    for cell in cells:
        text = clean(str(cell.text))
        is_header = int(cell.start_row_offset_idx) < max(header_rows, 1)
        first_row = max(0, int(cell.start_row_offset_idx))
        first_col = max(0, int(cell.start_col_offset_idx))
        for r in range(first_row, min(int(cell.end_row_offset_idx), rows)):
            for c in range(first_col, min(int(cell.end_col_offset_idx), columns)):
                # A spanning header labels every column it covers. A spanning data cell
                # fills its first slot only; repeats would duplicate its value.
                if r == first_row and (c == first_col or is_header):
                    grid[r][c] = text
    return normalize_table(grid, header_rows=header_rows or None, caption=caption)


def convert(
    converter: Any, data: bytes, fmt: str, warnings: list[str] | None = None
) -> list[RawBlock]:
    """Run a Docling converter over ``data`` and map its items to ``RawBlock`` s.

    Content that yields no text is described in ``warnings`` (item type and page only).
    """
    with tempfile.TemporaryDirectory(prefix="ledger-docling-") as directory:
        path = Path(directory) / f"input{_SUFFIX[fmt]}"
        path.write_bytes(data)
        try:
            result = converter.convert(str(path))
        except Exception:  # Docling raises many types; never echo content-bearing messages
            raise ParseError("Docling failed to convert the document") from None
    document = result.document
    raw: list[RawBlock] = []
    for item, level in document.iterate_items():
        label = _label(item)
        if label in _SKIPPED_LABELS:
            continue
        if hasattr(item, "data") and hasattr(item.data, "table_cells"):
            captions = [clean(c.resolve(document).text) for c in getattr(item, "captions", [])]
            table = _table(item, document, captions[0] if captions else None)
            if table is not None:
                raw.append(
                    RawBlock(
                        "table",
                        page=_page(item),
                        table=table,
                        caption=captions[0] if captions else None,
                    )
                )
            continue
        text = clean(str(getattr(item, "text", "")))
        if not text:
            if warnings is not None:
                page = _page(item)
                warnings.append(f"skipped {label}" + (f" on page {page}" if page else ""))
            continue
        if label == "title":
            raw.append(RawBlock("heading", text, 1, _page(item)))
        elif label == "section_header":
            raw.append(
                RawBlock("heading", text, int(getattr(item, "level", level)) + 1, _page(item))
            )
        else:  # every other item with text is evidence, whatever Docling calls it
            prefix = "- " if label == "list_item" else ""
            raw.append(RawBlock("paragraph", prefix + str(item.text).strip(), 0, _page(item)))
    if warnings is not None and fmt == "pdf":
        read = {block.page for block in raw}
        warnings.extend(
            f"no text extracted from page {page}; it may need OCR"
            for page in sorted(getattr(document, "pages", None) or {})
            if page not in read
        )
    return raw


class DoclingParser:
    """Layout-aware parsing through IBM Docling (lazy import; needs the ``docling`` extra)."""

    name = "docling"
    formats = frozenset({"pdf", "docx", "pptx", "xlsx"})

    def __init__(self, converter: Any | None = None) -> None:
        self._converter = converter

    def supports(self, fmt: str) -> bool:
        return fmt in self.formats

    @staticmethod
    def available() -> bool:
        try:
            importlib.import_module("docling.document_converter")
        except ImportError:
            return False
        return True

    def _load(self) -> Any:
        if self._converter is None:
            try:
                module = importlib.import_module("docling.document_converter")
            except ImportError:
                raise ParserUnavailableError(
                    "Docling is not installed; parsing PDF/DOCX/PPTX/XLSX needs the 'docling' "
                    "extra (`uv sync --package ledger-rag --extra docling` or "
                    "`pip install 'ledger-rag[docling]'`)"
                ) from None
            self._converter = module.DocumentConverter()
        return self._converter

    def parse(self, data: bytes, *, fmt: str, filename: str) -> ParsedDocument:
        warnings: list[str] = []
        raw = convert(self._load(), data, fmt, warnings)
        if not raw:
            raise ParseError("Docling found no text in the document")
        stem = filename.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        title = next((b.text for b in raw if b.kind == "heading" and b.level == 1), stem)
        return Assembler(self.name, fmt, title, warnings).assemble(raw)
