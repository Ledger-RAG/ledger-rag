"""Financial document parsing: normalized blocks with tables, sections and pages.

``default_registry`` registers the dependency-free native parser (HTML/SEC EDGAR,
Markdown, CSV/TSV, text) and the optional Docling adapter (PDF, DOCX, PPTX, XLSX).
"""

from ledger_rag.ingestion.parsers.base import (
    ParseError,
    Parser,
    ParserRegistry,
    ParserUnavailableError,
    UnsupportedFormatError,
    detect_format,
)
from ledger_rag.ingestion.parsers.docling import DoclingParser
from ledger_rag.ingestion.parsers.model import Block, ParsedDocument, Span, Table
from ledger_rag.ingestion.parsers.native import NativeParser


def default_registry() -> ParserRegistry:
    return ParserRegistry([NativeParser(), DoclingParser()])


__all__ = [
    "Block",
    "DoclingParser",
    "NativeParser",
    "ParseError",
    "ParsedDocument",
    "Parser",
    "ParserRegistry",
    "ParserUnavailableError",
    "Span",
    "Table",
    "UnsupportedFormatError",
    "default_registry",
    "detect_format",
]
