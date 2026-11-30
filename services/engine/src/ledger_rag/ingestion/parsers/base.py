"""Parser protocol, format detection and the registry.

No silent degradation: an unsupported format, a missing optional parser or a parse
failure is an explicit error that names the file's extension, never its content.
"""

from pathlib import PurePosixPath
from typing import Protocol

from ledger_rag.ingestion.parsers.model import ParsedDocument

MAX_BYTES = 25_000_000

EXTENSIONS: dict[str, str] = {
    ".htm": "html",
    ".html": "html",
    ".xhtml": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "text",
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
}


class ParseError(ValueError):
    """The document cannot be parsed; messages never include document content."""


class UnsupportedFormatError(ParseError):
    """No registered parser handles this file format."""


class ParserUnavailableError(ParseError):
    """The parser that handles this format is not installed."""


def detect_format(filename: str) -> str:
    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    try:
        return EXTENSIONS[suffix]
    except KeyError:
        raise UnsupportedFormatError(
            f"Unsupported document format {suffix or '(no extension)'!r}; "
            f"supported: {', '.join(sorted(EXTENSIONS))}"
        ) from None


class Parser(Protocol):
    name: str

    def supports(self, fmt: str) -> bool: ...

    def parse(self, data: bytes, *, fmt: str, filename: str) -> ParsedDocument: ...


class ParserRegistry:
    """Ordered parsers; ``auto`` picks the first that supports the format."""

    def __init__(self, parsers: list[Parser] | None = None) -> None:
        self._parsers: dict[str, Parser] = {}
        for parser in parsers or []:
            self.register(parser)

    def register(self, parser: Parser) -> None:
        if parser.name in self._parsers or parser.name == "auto":
            raise ValueError(f"Parser name {parser.name!r} is already registered or reserved")
        self._parsers[parser.name] = parser

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._parsers)

    def select(self, fmt: str, parser: str = "auto") -> Parser:
        if parser != "auto":
            chosen = self._parsers.get(parser)
            if chosen is None:
                raise ParseError(f"Unknown parser {parser!r}; registered: {', '.join(self.names)}")
            if not chosen.supports(fmt):
                raise UnsupportedFormatError(f"Parser {parser!r} does not support {fmt!r}")
            return chosen
        for candidate in self._parsers.values():
            if candidate.supports(fmt):
                return candidate
        raise UnsupportedFormatError(f"No registered parser supports {fmt!r}")

    def parse(self, data: bytes, filename: str, *, parser: str = "auto") -> ParsedDocument:
        if not data or not data.strip():
            raise ParseError("Document is empty")
        if len(data) > MAX_BYTES:
            raise ParseError(f"Document exceeds {MAX_BYTES // 1_000_000} MB")
        fmt = detect_format(filename)
        parsed = self.select(fmt, parser).parse(data, fmt=fmt, filename=filename)
        if not parsed.text.strip():
            raise ParseError("Parser produced no text")
        return parsed
