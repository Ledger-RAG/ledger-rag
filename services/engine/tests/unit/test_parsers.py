"""Document parsers: native HTML/SEC, Markdown, CSV/TSV, text, Docling adapter, registry."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ledger_rag.core.models import Document
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.ingestion.parsers import (
    DoclingParser,
    NativeParser,
    ParseError,
    ParserRegistry,
    ParserUnavailableError,
    UnsupportedFormatError,
    default_registry,
    detect_format,
)
from ledger_rag.ingestion.parsers.docling import convert
from ledger_rag.ingestion.parsers.documents import annotate_chunks, parse_document
from ledger_rag.ingestion.parsers.tables import is_value, merge_symbols, normalize_table

EDGAR = b"""<html><head><title>ACME Corp 10-K 2024</title><style>p{color:red}</style></head>
<body>
<div style="text-align:center">PART II</div>
<p><b>Item 7. Management&#8217;s Discussion and Analysis</b></p>
<p>Revenue grew strongly in fiscal 2024.&nbsp;The following table summarizes results
(in millions):</p>
<table>
<tr><td></td><td colspan="4">Year Ended December 31,</td></tr>
<tr><td></td><td colspan="2">2024</td><td colspan="2">2023</td></tr>
<tr><td>Net revenue</td><td>$</td><td>1,234.5</td><td>$</td><td>1,100.0</td></tr>
<tr><td>Net loss</td><td>$</td><td>(12.0</td><td>)</td><td>(8.0</td><td>)</td></tr>
<tr><td>Margin</td><td></td><td>15.5</td><td>%</td><td>14.0</td><td>%</td></tr>
</table>
<hr style="page-break-after:always"/>
<p>12</p>
<p>Item 8. Financial Statements</p>
<p>Cash was $5 million.</p>
</body></html>"""


def test_sec_html_tables_sections_pages() -> None:
    parsed = NativeParser().parse(EDGAR, fmt="html", filename="acme-10k.htm")
    assert parsed.title == "ACME Corp 10-K 2024"
    assert parsed.parser == "native"
    assert "color:red" not in parsed.text
    assert "Management’s Discussion" in parsed.text
    table = parsed.tables[0]
    assert table.header == ("", "Year Ended December 31, 2024", "Year Ended December 31, 2023")
    rows = {row[0]: row[1:] for row in table.rows}
    assert rows["Net revenue"] == ("$1,234.5", "$1,100.0")
    assert rows["Net loss"] == ("($12.0)", "(8.0)")
    assert rows["Margin"] == ("15.5%", "14.0%")
    # Table keeps its introducing sentence as caption and is not re-labelled.
    assert "Table (" not in parsed.text
    headings = [(b.level, b.text) for b in parsed.blocks if b.kind == "heading"]
    assert headings[0] == (1, "PART II")
    assert headings[1][0] == 2 and headings[1][1].startswith("Item 7.")
    assert headings[2][1].startswith("Item 8.")
    # Page break advances the page; the bare page number "12" is dropped.
    assert parsed.pages == (1, 2)
    assert "\n\n12\n\n" not in parsed.text
    last = parsed.blocks[-1]
    assert last.page == 2 and last.section == ("PART II", "Item 8. Financial Statements")


def test_table_without_intro_gets_section_context_line() -> None:
    html = (
        b"<h2>Segments</h2><table><tr><th>Segment</th><th>Sales</th></tr>"
        b"<tr><td>A</td><td>10</td></tr></table>"
    )
    parsed = NativeParser().parse(html, fmt="html", filename="x.html")
    assert "Table (Section: Segments; page 1):" in parsed.text
    assert "| Segment | Sales |" in parsed.text and "| A | 10 |" in parsed.text
    assert "| --- | --- |" in parsed.text


def test_html_caption_and_layout_table() -> None:
    html = (
        b"<table><caption>Table 1: Revenue</caption><thead><tr><th>Item</th><th>FY24</th></tr>"
        b"</thead><tr><td>Rev</td><td>5</td></tr></table>"
        b"<table><tr><td>Item 1A. Risk Factors</td></tr>"
        b"<tr><td>Plain layout paragraph.</td></tr></table>"
    )
    parsed = NativeParser().parse(html, fmt="html", filename="x.html")
    assert parsed.tables[0].caption == "Table 1: Revenue"
    assert "Table 1: Revenue (page 1):" in parsed.text
    assert any(b.kind == "heading" and b.text.startswith("Item 1A.") for b in parsed.blocks)
    assert parsed.blocks[-1].kind == "paragraph"


def test_html_nested_tables_and_cap() -> None:
    nested = (
        b"<table><tr><td>A</td><td><table><tr><td>x</td></tr></table></td></tr></table><p>done</p>"
    )
    assert "done" in NativeParser().parse(nested, fmt="html", filename="n.html").text
    with pytest.raises(ParseError, match="no text"):
        NativeParser().parse(b"<html><script>x()</script></html>", fmt="html", filename="e.html")


def test_markdown_headings_tables_fences() -> None:
    md = (
        b"# Report\n\nIntro paragraph.\n\n## Results\n\n| Metric | 2024 |\n|:--|--:|\n"
        b"| Revenue | 10 |\n| Cost | 4 |\n\n```\n| not | table |\n```\n\n### Detail\nText.\n"
    )
    parsed = NativeParser().parse(md, fmt="markdown", filename="r.md")
    assert parsed.title == "Report"
    table = parsed.tables[0]
    assert table.header == ("Metric", "2024") and table.rows == (("Revenue", "10"), ("Cost", "4"))
    assert parsed.blocks[-1].section == ("Report", "Results", "Detail")
    assert "```\n| not | table |\n```" in parsed.text
    with pytest.raises(ParseError, match="unterminated"):
        NativeParser().parse(b"```\ncode", fmt="markdown", filename="r.md")
    with pytest.raises(ParseError, match="wider"):
        NativeParser().parse(b"| a |\n|---|\n| 1 | 2 |", fmt="markdown", filename="r.md")


def test_html_rowspan_keeps_later_columns_aligned() -> None:
    html = (
        b"<table><thead><tr><th>Segment</th><th>Region</th><th>2024</th></tr></thead>"
        b'<tr><td rowspan="2">Americas</td><td>US</td><td>10</td></tr>'
        b"<tr><td>Canada</td><td>5</td></tr>"
        b"<tr><td>Europe</td><td>UK</td><td>7</td></tr></table>"
    )
    table = NativeParser().parse(html, fmt="html", filename="r.html").tables[0]
    assert table.header == ("Segment", "Region", "2024")
    assert table.rows == (
        ("Americas", "US", "10"),
        ("Americas", "Canada", "5"),
        ("Europe", "UK", "7"),
    )


def test_html_rowspan_is_bounded_and_never_repeats_numbers() -> None:
    rows = b"".join(b"<tr><td>%d</td></tr>" % n for n in range(60))
    html = (
        b"<table><tr><th>Label</th><th>Value</th></tr>"
        b'<tr><td rowspan="999999">Stub</td><td>1</td></tr>' + rows + b"</table>"
    )
    table = NativeParser().parse(html, fmt="html", filename="r.html").tables[0]
    assert table.rows[0] == ("Stub", "1") and table.rows[49] == ("Stub", "48")
    assert table.rows[50][0] != "Stub"  # the span stops after MAX_ROWSPAN rows
    numbers = (
        b'<table><tr><th>A</th><th>B</th></tr><tr><td rowspan="2">5</td><td>x</td></tr>'
        b"<tr><td>y</td></tr></table>"
    )
    rows = NativeParser().parse(numbers, fmt="html", filename="n.html").tables[0].rows
    assert rows == (("5", "x"), ("", "y"))


def test_html_head_text_does_not_leak_into_the_body() -> None:
    html = (
        b"<html><head><title>T</title>stray head text<meta charset=x></head>"
        b"<body><p>Body</p></body></html>"
    )
    parsed = NativeParser().parse(html, fmt="html", filename="h.html")
    assert parsed.title == "T" and "stray" not in parsed.text and "Body" in parsed.text


def test_delimited_cell_cap_matches_html(monkeypatch: pytest.MonkeyPatch) -> None:
    from ledger_rag.ingestion.parsers import native

    monkeypatch.setattr(native, "MAX_TABLE_CELLS", 5)
    with pytest.raises(ParseError, match="too large"):
        NativeParser().parse(b"a,b\n1,2\n3,4\n", fmt="csv", filename="big.csv")


def test_csv_tsv_strict() -> None:
    csv_data = b'Metric,2024,2023\nRevenue,10,9\nCost,"4,5",4\n'
    parsed = NativeParser().parse(csv_data, fmt="csv", filename="dir/fin.csv")
    assert parsed.title == "fin"
    assert parsed.tables[0].rows[1] == ("Cost", "4,5", "4")
    tsv = NativeParser().parse(b"a\tb\n1\t2\n", fmt="tsv", filename="t.tsv")
    assert tsv.tables[0].header == ("a", "b")
    for bad in (b"a,b\n1\n", b"a,a\n1,2\n", b"a,\n1,2\n", b"only,header\n"):
        with pytest.raises(ParseError):
            NativeParser().parse(bad, fmt="csv", filename="b.csv")


def test_plain_text_structure_and_encoding() -> None:
    text = (
        b"PART I\n\nItem 1. Business\n\nWe make   widgets.\nAcross lines.\n\n\n\nSecond paragraph."
    )
    parsed = NativeParser().parse(text, fmt="text", filename="a.txt")
    assert [b.kind for b in parsed.blocks] == ["heading", "heading", "paragraph", "paragraph"]
    assert parsed.blocks[2].text == "We make widgets. Across lines."
    assert (
        "café" in NativeParser().parse("café".encode("cp1252"), fmt="text", filename="a.txt").text
    )
    with pytest.raises(ParseError):
        NativeParser().parse(b"   \n\n  ", fmt="text", filename="a.txt")


def test_registry_errors_are_explicit() -> None:
    registry = default_registry()
    with pytest.raises(UnsupportedFormatError, match=r"\.exe"):
        registry.parse(b"MZ", "malware.exe")
    with pytest.raises(UnsupportedFormatError, match="no extension"):
        registry.parse(b"hi", "README")
    with pytest.raises(ParseError, match="empty"):
        registry.parse(b"  ", "a.txt")
    with pytest.raises(ParseError, match="Unknown parser"):
        registry.parse(b"hi", "a.txt", parser="nope")
    with pytest.raises(UnsupportedFormatError, match="does not support"):
        registry.parse(b"hi", "a.txt", parser="docling")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(NativeParser())
    assert registry.names == ("native", "docling")
    assert detect_format("A/B/Filing.HTM") == "html"


def test_pdf_without_docling_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real = importlib.import_module

    def block(name: str, *args: Any) -> Any:
        if name.startswith("docling"):
            raise ImportError(name)
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", block)
    assert not DoclingParser.available()
    with pytest.raises(ParserUnavailableError, match="docling"):
        default_registry().parse(b"%PDF-1.7 data", "filing.pdf")


class _Ref:
    def __init__(self, text: str) -> None:
        self.text = text

    def resolve(self, document: Any) -> "_Ref":
        return self


def _cell(text: str, r0: int, r1: int, c0: int, c1: int, header: bool = False) -> Any:
    return SimpleNamespace(
        text=text, start_row_offset_idx=r0, end_row_offset_idx=r1,
        start_col_offset_idx=c0, end_col_offset_idx=c1, column_header=header,
    )  # fmt: skip


class _FakeDocument:
    def iterate_items(self) -> list[tuple[Any, int]]:
        def item(label: str, text: str, page: int, **kw: Any) -> Any:
            return SimpleNamespace(
                label=SimpleNamespace(value=label),
                text=text,
                prov=[SimpleNamespace(page_no=page)],
                **kw,
            )

        table = SimpleNamespace(
            label=SimpleNamespace(value="table"),
            prov=[SimpleNamespace(page_no=3)],
            captions=[_Ref("Table 2: Revenue by segment")],
            data=SimpleNamespace(
                num_rows=3,
                num_cols=3,
                table_cells=[
                    _cell("Segment", 0, 1, 0, 1, True),
                    _cell("2024", 0, 1, 1, 2, True),
                    _cell("2023", 0, 1, 2, 3, True),
                    _cell("North", 1, 2, 0, 1),
                    _cell("10", 1, 2, 1, 2),
                    _cell("9", 1, 2, 2, 3),
                    _cell("South", 2, 3, 0, 1),
                    _cell("7", 2, 3, 1, 3),  # spans two columns
                ],
            ),
        )
        return [
            (item("page_header", "ACME 10-K", 1), 0),
            (item("title", "ACME Annual Report", 1), 0),
            (item("section_header", "Business", 2, level=1), 1),
            (item("text", "We sell things.", 2), 2),
            (item("list_item", "First point", 2), 2),
            (table, 2),
        ]


class _FakeConverter:
    def convert(self, path: str) -> Any:
        assert path.endswith(".pdf")
        return SimpleNamespace(document=_FakeDocument())


def test_docling_adapter_maps_items_without_importing_docling() -> None:
    parser = DoclingParser(converter=_FakeConverter())
    parsed = parser.parse(b"%PDF", fmt="pdf", filename="annual.pdf")
    assert parsed.parser == "docling" and parsed.title == "ACME Annual Report"
    assert "ACME 10-K" not in parsed.text  # page header dropped
    assert parsed.pages == (1, 2, 3)
    assert "- First point" in parsed.text
    table = parsed.tables[0]
    assert table.header == ("Segment", "2024", "2023")
    assert table.rows == (("North", "10", "9"), ("South", "7", ""))
    assert table.caption == "Table 2: Revenue by segment"
    block = parsed.blocks[-1]
    assert block.page == 3 and block.section == ("ACME Annual Report", "Business")


def test_docling_negative_offsets_are_clamped() -> None:
    from ledger_rag.ingestion.parsers.docling import _table

    item = SimpleNamespace(
        data=SimpleNamespace(
            num_rows=2,
            num_cols=2,
            table_cells=[
                _cell("Name", -1, 1, -2, 1, True),
                _cell("Value", 0, 1, 1, 2, True),
                _cell("Rev", 1, 2, 0, 1),
                _cell("5", 1, 2, 1, 2),
            ],
        )
    )
    table = _table(item, None, None)
    assert table is not None and table.header == ("Name", "Value")
    assert table.rows == (("Rev", "5"),)


def test_docling_conversion_error_is_sanitized() -> None:
    class Boom:
        def convert(self, path: str) -> Any:
            raise RuntimeError("secret filing text here")

    with pytest.raises(ParseError) as error:
        convert(Boom(), b"x", "pdf")
    assert "secret" not in str(error.value) and error.value.__cause__ is None


def test_table_helpers() -> None:
    assert merge_symbols(["Cost", "$", "1", "", "(2", ")"]) == ["Cost", "", "$1", "", "(2)", ""]
    assert merge_symbols(["", "$", "5", "%"]) == ["", "", "$5%", ""]
    assert is_value("(1,234.5)") and is_value("—") and is_value("12%")
    assert not is_value("2024") and not is_value("Revenue")
    assert normalize_table([["", ""], [" ", ""]]) is None
    table = normalize_table([["Year", "Sales"], ["Q1", "5"]])
    assert table is not None and table.header == ("Year", "Sales")


def test_parse_document_and_chunk_provenance() -> None:
    document, parsed = parse_document(
        default_registry(),
        EDGAR,
        "acme.htm",
        document_id="acme-10k",
        tenant_id="acme",
        published_at=date(2025, 2, 1),
        source="https://sec.test/acme",
        allowed_groups=["analysts"],
        metadata={"company": "ACME"},
    )
    assert isinstance(document, Document)
    assert document.metadata == {"parser": "native", "format": "html", "company": "ACME"}
    assert document.allowed_groups == ["analysts"] and document.published_at == date(2025, 2, 1)
    for profile in ("v1", "v2"):
        chunks = annotate_chunks(
            parsed, chunk_document(document, max_chars=250, overlap=20, profile=profile)
        )  # type: ignore[arg-type]
        assert any(c.metadata.get("pages") in {"1", "1-2"} for c in chunks)
        assert any("Item 7" in c.metadata.get("section", "") for c in chunks)
    v2 = chunk_document(document, max_chars=250, overlap=20, profile="v2")
    table_chunk = next(c for c in v2 if "Net revenue" in c.text)
    assert (
        table_chunk.metadata["section"] == "PART II > Item 7. Management’s Discussion and Analysis"
    )
    assert "Section: PART II > Item 7. Management’s Discussion and Analysis" in (
        table_chunk.index_text or ""
    )
    assert "| Net revenue |" in table_chunk.text  # header preserved with the rows


def test_oversized_table_chunks_repeat_header() -> None:
    rows = "\n".join(f"{i},{i * 3}" for i in range(400))
    parsed = NativeParser().parse(f"Metric,Value\n{rows}\n".encode(), fmt="csv", filename="m.csv")
    document, _ = parse_document(
        ParserRegistry([NativeParser()]), f"Metric,Value\n{rows}\n".encode(), "m.csv",
        document_id="m", tenant_id="t", published_at=date(2025, 1, 1), source="file:m.csv",
    )  # fmt: skip
    chunks = chunk_document(document, max_chars=600)
    assert len(chunks) > 2 and parsed.tables[0].rows[-1] == ("399", "1197")
    assert all("| Metric | Value |" in c.text for c in chunks)


def test_files_source_builds_documents_through_the_corpus_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ledger_rag.corpus.pipeline import plan
    from ledger_rag.corpus.sources import SourceError, load_documents
    from ledger_rag.corpus.spec import CorpusSpec

    def spec(path: str = "filings", **source: Any) -> CorpusSpec:
        return CorpusSpec.model_validate(
            {
                "id": "filings",
                "description": "Filings",
                "tenant": "acme",
                "source": {"kind": "files", "path": path, **source},
                "processing": {"chunk_profile": "v2"},
                "embedding": {
                    "model": "test-org/test-model",
                    "revision": "a" * 40,
                    "dimensions": 32,
                },
                "index": {"alias": "filings_idx"},
            }
        )

    root = tmp_path / "filings"
    root.mkdir()
    (root / "acme.htm").write_bytes(EDGAR)
    (root / "kpi.csv").write_bytes(b"Metric,Value\nRevenue,10\n")
    (root / "manifest.jsonl").write_text(
        '{"file":"acme.htm","id":"acme-10k","published_at":"2025-02-01",'
        '"allowed_groups":["analysts"],"metadata":{"company":"ACME"}}\n'
        '{"file":"kpi.csv","id":"kpi","published_at":"2025-02-01"}\n'
    )
    documents = list(load_documents(spec(), tmp_path))
    assert [d.id for d in documents] == ["acme-10k", "kpi"]
    assert documents[0].allowed_groups == ["analysts"] and documents[1].allowed_groups == []
    planned = plan(spec(), documents)
    assert planned.passed
    sections = {c.metadata.get("section") for c in planned.chunks["acme-10k"]}
    assert sections == {"PART II"} and planned.chunks["kpi"][0].metadata["parser"] == "native"

    (root / "manifest.jsonl").write_text(
        '{"file":"../escape.txt","id":"x","published_at":"2025-01-01"}\n'
    )
    with pytest.raises(SourceError, match="outside"):
        list(load_documents(spec(), tmp_path))
    (root / "bad.exe").write_bytes(b"MZ")
    (root / "manifest.jsonl").write_text(
        '{"file":"bad.exe","id":"x","published_at":"2025-01-01"}\n'
    )
    with pytest.raises(SourceError, match="Unsupported document format"):
        list(load_documents(spec(), tmp_path))
    (root / "huge.txt").write_bytes(b"x")
    (root / "manifest.jsonl").write_text(
        '{"file":"huge.txt","id":"x","published_at":"2025-01-01"}\n'
    )
    monkeypatch.setattr("ledger_rag.corpus.sources.MAX_BYTES", 0)
    with pytest.raises(SourceError, match="exceeds"):
        list(load_documents(spec(), tmp_path))
    monkeypatch.undo()
    (root / "manifest.jsonl").write_text('{"file":"kpi.csv","id":"x"}\n')
    with pytest.raises(SourceError, match="Invalid manifest entry"):
        list(load_documents(spec(), tmp_path))
    with pytest.raises(SourceError, match="no manifest"):
        list(load_documents(spec("missing"), tmp_path))
    with pytest.raises(ValueError, match="only to a files source"):
        CorpusSpec.model_validate(
            {
                **spec().model_dump(),
                "source": {"kind": "jsonl", "path": "a.jsonl", "parser": "native"},
            }
        )
