"""Parsers and chunking must not lose, move or invent what the source shows."""

import re
from datetime import date
from html.parser import HTMLParser
from types import SimpleNamespace
from typing import Any

import pytest

from ledger_rag.core.models import Chunk, Document
from ledger_rag.ingestion.chunking import ChunkProfile, chunk_document
from ledger_rag.ingestion.parsers import DoclingParser, NativeParser, ParsedDocument, ParseError
from ledger_rag.ingestion.parsers.tables import normalize_table


def _html(body: str) -> ParsedDocument:
    return NativeParser().parse(body.encode(), fmt="html", filename="x.html")


def _rows(*rows: list[str], tag: str = "td", attrs: str = "") -> str:
    body = "".join("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>" for row in rows)
    return f"<table{attrs}>{body}</table>"


def _cell(text: str, row: int, column: int, *, span: int = 1, header: bool = False) -> Any:
    return SimpleNamespace(
        text=text, column_header=header,
        start_row_offset_idx=row, end_row_offset_idx=row + 1,
        start_col_offset_idx=column, end_col_offset_idx=column + span,
    )  # fmt: skip


def _item(label: str, page: int = 1, **values: Any) -> Any:
    return SimpleNamespace(
        label=SimpleNamespace(value=label), prov=[SimpleNamespace(page_no=page)], **values
    )


def _docling(items: list[Any], pages: tuple[int, ...] = ()) -> ParsedDocument:
    document = SimpleNamespace(
        iterate_items=lambda: [(item, 1) for item in items], pages=dict.fromkeys(pages)
    )
    converter = SimpleNamespace(convert=lambda path: SimpleNamespace(document=document))
    return DoclingParser(converter=converter).parse(b"%PDF", fmt="pdf", filename="a.pdf")


def _quarter_table(first: bool, second: bool) -> Any:
    """Cells as real Docling emits them: DOCX/XLSX flag only the first header row, the
    PDF table model only the second."""
    cells = [
        _cell("$ in millions", 0, 0, header=first),
        _cell("2024", 0, 1, span=2, header=first),
        _cell("2023", 0, 3, span=2, header=first),
        _cell("", 1, 0, header=second),
        *[_cell(q, 1, i, header=second) for i, q in enumerate(["Q1", "Q2", "Q1", "Q2"], 1)],
        *[_cell(v, 2, i) for i, v in enumerate(["Net revenue", "37", "74", "111", "148"])],
    ]
    return _item("table", data=SimpleNamespace(num_rows=3, num_cols=5, table_cells=cells))


@pytest.mark.parametrize(
    ("first", "second"),
    [(False, True), (True, False), (True, True)],
    ids=["pdf", "docx-xlsx", "both"],
)
def test_docling_two_level_headers_keep_every_period(first: bool, second: bool) -> None:
    table = _docling([_quarter_table(first, second)]).tables[0]
    assert table.header == ("$ in millions", "2024 Q1", "2024 Q2", "2023 Q1", "2023 Q2")
    assert table.rows == (("Net revenue", "37", "74", "111", "148"),)


def test_blank_stub_above_a_column_does_not_shift_the_header_left() -> None:
    table = normalize_table(
        [["", "", "Year ended 2024"], ["Item", "Note", "$m"], ["Revenue", "4", "90"]],
        header_rows=2,
    )
    assert table is not None and table.header == ("Item", "Note", "Year ended 2024 $m")
    assert table.rows == (("Revenue", "4", "90"),)


def test_header_text_over_empty_columns_is_never_dropped() -> None:
    table = normalize_table(
        [["", "2024", "", "2023", ""], ["Rev", "", "1", "", "2"], ["Cost", "", "3", "", ""]],
        header_rows=1,
    )
    assert table is not None
    assert {"2024", "2023"} <= set(table.header)


def test_one_row_tables_and_bullet_tables_keep_all_text() -> None:
    bullet = _html(_rows(["&#8226;", "We may lose our largest customer, 38% of revenue."]))
    assert bullet.text == "- We may lose our largest customer, 38% of revenue."
    assert _html(_rows(["Total debt", "$", "4,500"])).text == "Total debt $4,500"
    listed = _html(_rows(["(a)", "First covenant."], ["(b)", "Second covenant."]))
    assert listed.text == "(a) First covenant.\n\n(b) Second covenant."
    heading = _html(_rows(["Item 7.", "Liquidity"]))
    assert heading.blocks[0].kind == "heading"
    captioned = _html("<table><caption>Debt due</caption><tr><td>2027</td></tr></table>")
    assert "Debt due" in captioned.text and "2027" in captioned.text
    header_only = normalize_table([["Total debt", "4,500"]])
    assert header_only is not None and header_only.header == ("Total debt", "4,500")


def test_text_only_tables_have_exactly_one_header_row() -> None:
    people = _html(
        _rows(["Name", "Position"], ["Jane Doe", "CEO"], ["John Roe", "CFO"], ["Ann Poe", "COO"])
    ).tables[0]
    assert people.header == ("Name", "Position") and len(people.rows) == 3
    stores = _html(_rows(["Region", "Stores"], ["EU", "2010"], ["US", "1999"], ["APAC", "35"]))
    assert stores.tables[0].header == ("Region", "Stores")
    assert stores.tables[0].rows[0] == ("EU", "2010")
    corner = _html(_rows(["", "Position"], ["Jane Doe", "CEO"], ["John Roe", "CFO"])).tables[0]
    assert corner.header == ("", "Position")


def test_row_header_cells_do_not_turn_data_rows_into_the_table_header() -> None:
    table = _html(
        "<table><tr><th>Item</th><th>FY24</th></tr><tr><th>Revenue</th><td>5</td></tr>"
        "<tr><th>Cost</th><td>3</td></tr></table>"
    ).tables[0]
    assert table.header == ("Item", "FY24")
    assert table.rows == (("Revenue", "5"), ("Cost", "3"))


def test_block_tags_in_a_cell_separate_words_and_numbers() -> None:
    table = _html(
        _rows(["<p>Net</p><p>revenue</p>", "<div>1,200</div><div>450</div>"], ["Cost", "7"])
    ).text
    assert "Net revenue" in table and "1,200 450" in table


def test_nested_data_table_survives_inside_a_layout_table() -> None:
    inner = _rows(["Item", "2024"], ["Revenue", "1,200"])
    parsed = _html(_rows(["Results"], [inner], ["After the table."]))
    assert parsed.tables[0].header == ("Item", "2024")
    assert parsed.tables[0].rows == (("Revenue", "1,200"),)
    text = parsed.text
    assert text.index("Results") < text.index("| Revenue |") < text.index("After the table.")


def test_nested_alignment_table_stays_in_its_cell() -> None:
    inner = _rows(["$", "1,200"])
    table = _html(_rows(["Item", "2024"], ["Revenue", inner], ["Cost", "7"])).tables[0]
    assert table.rows == (("Revenue", "$1,200"), ("Cost", "7"))


def test_omitted_end_tags_and_unclosed_tables_keep_text() -> None:
    table = _html("<table><tr><td>Item<td>2024<tr><td>Revenue<td>5</table>").tables[0]
    assert table.header == ("Item", "2024") and table.rows == (("Revenue", "5"),)
    assert "Revenue" in _html("<table><tr><td>Item<td>2024<tr><td>Revenue<td>5").text


@pytest.mark.parametrize("style", ["page-break-before:always", "break-after: page"])
def test_page_break_styles_keep_table_and_heading_structure(style: str) -> None:
    attrs = f' style="{style}"'
    table = _html("<p>Intro</p>" + _rows(["Item", "2024"], ["Revenue", "1,200"], attrs=attrs))
    assert table.tables[0].rows == (("Revenue", "1,200"),)
    heading = _html(f"<p>Intro</p><h2{attrs}>Liquidity</h2><p>Cash.</p>")
    assert [b.text for b in heading.blocks if b.kind == "heading"] == ["Liquidity"]
    assert heading.blocks[-1].page == 2 and heading.blocks[0].page == 1
    row = _html(
        f"<table><tr><td>A</td><td>B</td></tr><tr{attrs}><td>Rev</td><td>5</td></tr></table>"
    )
    assert row.tables[0].rows == (("Rev", "5"),)
    assert _html(f"<p>Zero</p><p{attrs}>One</p><p>Two</p>").pages == (1, 2)


def test_bare_numbers_are_dropped_only_next_to_a_page_break() -> None:
    assert "450" in _html("<p>Intro</p><div>Employees</div><div>450</div><p>More</p>").text
    footer = _html('<p>Body</p><p>12</p><hr style="page-break-after:always"><p>13</p><p>Next</p>')
    assert footer.text == "Body\n\nNext"
    wrapped = _html('<div style="page-break-after:always"><p>Body</p><p>3</p></div><p>More</p>')
    assert wrapped.text == "Body\n\nMore"


def test_hidden_content_is_not_indexed() -> None:
    parsed = _html(
        "<div style='display: none'><ix:header><ix:hidden>0000320193</ix:hidden></ix:header></div>"
        "<ix:header><div>false</div></ix:header><p hidden>secret</p><img hidden>"
        "<span style='color:red;display:none'>gone</span><p>Visible 10-K text.</p>"
    )
    assert parsed.text == "Visible 10-K text."
    with pytest.raises(ParseError, match="hidden"):
        _html("<p>a</p><div style='display:none'>never closed<p>lost</p>")


def test_utf16_is_decoded_and_nul_bytes_are_rejected() -> None:
    parsed = NativeParser().parse("Revenue 10".encode("utf-16"), fmt="text", filename="a.txt")
    assert parsed.text == "Revenue 10"
    with pytest.raises(ParseError, match="NUL"):
        NativeParser().parse("Revenue".encode("utf-16-le"), fmt="text", filename="a.txt")


@pytest.mark.parametrize("delimiter", [";", "|", "\t", ","])
def test_csv_delimiter_is_detected(delimiter: str) -> None:
    data = delimiter.join(["account", "period", "amount"]) + "\n"
    data += delimiter.join(["cash", "2024", '"1,5"']) + "\n"
    table = NativeParser().parse(data.encode(), fmt="csv", filename="a.csv").tables[0]
    assert table.header == ("account", "period", "amount")
    assert table.rows == (("cash", "2024", "1,5"),)


def test_csv_with_undetectable_delimiter_fails() -> None:
    for fmt, data in (("tsv", b"a;b\n1;2\n"), ("csv", b"a;b, c;d\n1;2, 3;4\n")):
        with pytest.raises(ParseError, match="delimiter"):
            NativeParser().parse(data, fmt=fmt, filename=f"a.{fmt}")


def test_fixed_width_text_keeps_its_lines() -> None:
    data = (
        b"Item          2024      2023\nRevenue      1,200     1,000\n"
        b"Net loss      (50)      (20)\n"
    )
    parsed = NativeParser().parse(data, fmt="text", filename="a.txt")
    assert parsed.text.splitlines()[1] == "Revenue      1,200     1,000"


def test_docling_records_skipped_content_and_keeps_unknown_text_items() -> None:
    parsed = _docling(
        [_item("picture", page=2), _item("reference", text="See note 4.")], pages=(1, 2, 3)
    )
    assert "See note 4." in parsed.text
    assert any("picture" in w and "page 2" in w for w in parsed.warnings)
    assert any("page 3" in w and "OCR" in w for w in parsed.warnings)


# -- chunking of parsed documents ----------------------------------------------------

_NUMBERS = re.compile(r"\d(?:[\d,.]*\d)?")
_TOKENS = re.compile(r"\d(?:[\d,.]*\d)?|[^\W\d_]+")


def _document(text: str) -> Document:
    return Document(
        id="d", tenant_id="t", title="T", text=text, source="s",
        published_at=date(2025, 1, 1), metadata={"parser": "native"},
    )  # fmt: skip


def _chunks(parsed: ParsedDocument, profile: ChunkProfile, size: int = 1800) -> list[Chunk]:
    return chunk_document(
        _document(parsed.text), max_chars=size, overlap=size // 10, profile=profile
    )


def _assert_no_invented_numbers(chunks: list[Chunk], source: str) -> None:
    allowed = set(_NUMBERS.findall(source))
    for chunk in chunks:
        assert set(_NUMBERS.findall(chunk.text)) <= allowed


@pytest.mark.parametrize("profile", ["v1", "v2"])
def test_large_parsed_table_repeats_its_header_and_context(profile: ChunkProfile) -> None:
    rows = [[f"Subsidiary {i:03}", f"{i * 7},{i:03}", f"{i},838"] for i in range(1, 151)]
    body = "<h2>Segment results</h2>" + _rows(["Name", "Revenue", "Assets"], *rows)
    parsed = _html(body)
    chunks = _chunks(parsed, profile)
    assert len(chunks) > 3
    for chunk in (c for c in chunks if "Subsidiary" in c.text):
        for part in chunk.text.split("\n\n"):
            if "Subsidiary" in part:
                assert "| Name | Revenue | Assets |" in part
                if profile == "v1":
                    assert part.startswith("Table (Section: Segment results; page 1):")
                else:
                    assert "Section: Segment results" in (chunk.index_text or "")
        assert len(chunk.text) <= 1800
    _assert_no_invented_numbers(chunks, parsed.text)


@pytest.mark.parametrize("profile", ["v1", "v2"])
def test_wide_and_long_celled_tables_split_without_cutting_values(profile: ChunkProfile) -> None:
    wide = _rows(
        ["Metric", *[f"Fiscal quarter ended {i:02}" for i in range(40)]],
        ["Revenue", *[f"{i},123,456" for i in range(40)]],
    )
    notes = _rows(["Note", "Description"], ["7", " ".join(f"{i},500" for i in range(600))],
                  ["8", "short"])  # fmt: skip
    for body in (wide, notes):
        parsed = _html(body)
        chunks = _chunks(parsed, profile, 600)
        _assert_no_invented_numbers(chunks, parsed.text)
        assert all(len(c.text) <= 600 for c in chunks)
        joined = " ".join(c.text for c in chunks)
        assert set(_NUMBERS.findall(parsed.text)) <= set(_NUMBERS.findall(joined))
        label = "| Metric |" if body is wide else "| Note | Description |"
        for chunk in chunks:
            assert all(label in part for part in chunk.text.split("\n\n") if "|" in part)


def test_long_unpunctuated_parsed_prose_is_cut_between_words() -> None:
    text = " ".join(f"{i},250" for i in range(1000))
    profiles: tuple[ChunkProfile, ...] = ("v1", "v2")
    for profile in profiles:
        chunks = chunk_document(_document(text), profile=profile)
        assert len(chunks) > 1
        _assert_no_invented_numbers(chunks, text)


def test_unparsed_documents_keep_the_original_v1_splitting() -> None:
    text = "Table (page 1):\n| a | b |\n| --- | --- |\n" + "| row | 1,234 |\n" * 300
    document = _document(text).model_copy(update={"metadata": {}})
    chunks = chunk_document(document)
    assert chunks[1].text == text[1600:3400]  # byte-identical overlap windows


class _Visible(HTMLParser):
    """Independent reference: every tag separates words; hidden and script text is out."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.skip += tag in {"script", "style", "ix:header"}

    def handle_endtag(self, tag: str) -> None:
        self.skip -= tag in {"script", "style", "ix:header"}

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


_SOURCES = [
    _rows(["&#8226;", "We may lose a customer worth 38% of revenue."]),
    _rows(["Total debt", "$", "4,500"]),
    _rows(["Name", "Role"], ["Jane", "CEO"], ["", "and Secretary"]),
    _rows(["<p>Net</p><p>revenue</p>", "<div>1,200</div><div>450</div>"]),
    _rows(["Heading"], [_rows(["A", "B"], ["x", "9"])], ["tail 77"]),
    _rows(["", "2024", "", "2023", ""], ["Rev", "$", "1", "$", "2"], ["Cost", "", "3", "", ""]),
    _rows(["", "", "Year ended 2024"], ["Item", "Note", "Amount"], ["Rev", "4", "(90"], tag="td"),
    "<table><tr><td>a</td>loose words 5<td>b</td></tr></table>",
    "<ul><li>One 1</li><li>Two 2</li></ul><ix:header>999</ix:header><script>x=1</script>",
]


@pytest.mark.parametrize("source", _SOURCES)
def test_every_visible_word_and_number_is_parsed_and_none_is_invented(source: str) -> None:
    reference = _Visible()
    reference.feed(source)
    visible = set(_TOKENS.findall(" ".join(reference.parts)))
    parsed = _html(source)
    assert visible <= set(_TOKENS.findall(parsed.text))
    # "Table (page 1):" context lines are parser metadata, not source text.
    body = re.sub(r"^.*\(page \d+\):\n", "", parsed.text, flags=re.MULTILINE)
    assert set(_NUMBERS.findall(body)) <= visible
    profiles: tuple[ChunkProfile, ...] = ("v1", "v2")
    for profile in profiles:
        chunks = _chunks(parsed, profile, 200)
        _assert_no_invented_numbers(chunks, parsed.text)
