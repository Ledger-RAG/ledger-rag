"""Optional IBM Docling adapter for layout-aware PDF, DOCX, PPTX and XLSX parsing.

Docling pulls in PyTorch and downloads layout/table-structure model weights, so it is
never imported at module load: ``DoclingParser`` imports it on first use and raises
``ParserUnavailableError`` (install the ``docling`` package) when absent. There is no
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
    header_rows = 0
    for cell in cells:
        text = clean(str(cell.text))
        if getattr(cell, "column_header", False):
            header_rows = max(header_rows, int(cell.end_row_offset_idx))
        first_row = max(0, int(cell.start_row_offset_idx))
        first_col = max(0, int(cell.start_col_offset_idx))
        for r in range(first_row, min(int(cell.end_row_offset_idx), rows)):
            for c in range(first_col, min(int(cell.end_col_offset_idx), columns)):
                # A spanning cell fills its first slot; repeats would duplicate its value.
                if r == first_row and c == first_col:
                    grid[r][c] = text
    return normalize_table(grid, header_rows=header_rows or None, caption=caption)


def convert(converter: Any, data: bytes, fmt: str) -> list[RawBlock]:
    """Run a Docling converter over ``data`` and map its items to ``RawBlock`` s."""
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
            continue
        if label == "title":
            raw.append(RawBlock("heading", text, 1, _page(item)))
        elif label == "section_header":
            raw.append(
                RawBlock("heading", text, int(getattr(item, "level", level)) + 1, _page(item))
            )
        elif label in {"text", "paragraph", "list_item", "caption", "footnote", "formula", "code"}:
            prefix = "- " if label == "list_item" else ""
            raw.append(
                RawBlock(
                    "paragraph", prefix + str(getattr(item, "text", "")).strip(), 0, _page(item)
                )
            )
    return raw


class DoclingParser:
    """Layout-aware parsing through IBM Docling (lazy import; needs the ``docling`` package)."""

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
                    "Docling is not installed; install it with `uv pip install docling` "
                    "to parse PDF/DOCX/PPTX/XLSX"
                ) from None
            self._converter = module.DocumentConverter()
        return self._converter

    def parse(self, data: bytes, *, fmt: str, filename: str) -> ParsedDocument:
        raw = convert(self._load(), data, fmt)
        if not raw:
            raise ParseError("Docling found no text in the document")
        stem = filename.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        title = next((b.text for b in raw if b.kind == "heading" and b.level == 1), stem)
        return Assembler(self.name, fmt, title).assemble(raw)
