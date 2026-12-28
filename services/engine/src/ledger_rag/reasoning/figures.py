"""The figures of a passage and what the passage itself says each one is.

A number alone cannot be stated in an answer: it needs the row and period it belongs to. In a
pipe table those are the row label and the column header; in prose only the period is read,
and only where one clause names exactly one year. Whatever is not certain stays empty.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from ledger_rag.core.models import Citation
from ledger_rag.generation.program import (
    NumberMention,
    evidence_numbers,
    scale_known,
    state_number,
)
from ledger_rag.planning.analysis import METRICS, find_metrics, find_years

MAX_LABEL_CHARS = 80
PERCENT_UNITS = frozenset({"percent", "percentage_points", "bps"})
_PIPE = re.compile(r"(?<!\\)\|")
_RULE = re.compile(r"[\s:|=_+-]+")
_LETTERS = re.compile(r"[A-Za-z]{2,}")
_FOOTNOTE = re.compile(r"\s*(?:\(\d{1,2}\)|\[[^\]]*\]|[*\u2020\u2021]+)\s*$")
_SCALE_NOTE = re.compile(
    r"\s*\((?:[^()]*\b(?:thousands|millions|billions)\b[^()]*|[$\u20ac\u00a3]?\s*000s?)\)", re.I
)
_UNSAFE = re.compile(r"[^\w$%&'\u2019.,:;()/+ \u2013-]")
_CLAUSE = re.compile(
    r"[;:](?=\s)|,(?!\s?\d)|\b(?:and|but|while|whereas|compared|versus|vs|from|to|than)\b", re.I
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[$])|\n+")
_PERIOD_LEAD = re.compile(r"\W*(?:in|for|during|as of|at)\b[^,;]{0,40}\W*", re.I)
# A document line that imitates or dictates the reader's reply is no disclosure of figures.
_REPLY = re.compile(r"^\W*(?i:program|facts)\s*:|\bPROGRAM\s*:")
_RATE = re.compile(r"\b(?:margin|rate|return)\b", re.I)
# Two yearly reports of one company differ in the year of their title.
_YEAR_NAME = re.compile(r"\b(?:FY\s?)?(?:19|20)\d\d\b", re.I)
_SPAN = re.compile(r"\b(?:ended|ending|as of|at)\b", re.I)
_PLAIN_PERIOD = re.compile(
    r"(?:(?:fy|fiscal(?: year)?|q[1-4]|(?:first|second|third|fourth) quarter(?: of)?)\s*)*"
    r"(?:19|20)\d\d",
    re.I,
)


@dataclass(frozen=True)
class Figure:
    """One number of a passage; ``place`` is its table row, or its sentence in prose."""

    citation: Citation
    mention: NumberMention
    label: str = ""
    period: str = ""
    column: str = ""
    place: tuple[int, int] = (-1, 0)
    sentence: str = ""
    company: str = ""

    def state(self, *, signed: bool = True) -> str:
        return state_number(self.citation.quote, self.mention, signed=signed)

    @property
    def owner(self) -> str:
        """The company or, if that is unknown, the document the figure is of."""
        return self.company or _clean(_YEAR_NAME.sub(" ", self.citation.title))

    @property
    def years(self) -> frozenset[int]:
        """Fiscal years the period may be: one that ends in January started a year earlier."""
        years = set(find_years(self.period))
        if re.search(r"\b(?:jan|feb)", self.period, re.I):
            years |= {year - 1 for year in years}
        return frozenset(years)

    @property
    def amount(self) -> Decimal:
        return self.mention.operand_value

    @property
    def ratio(self) -> bool:
        return self.mention.unit in PERCENT_UNITS or self.mention.row_kind == "ratio"

    @property
    def scale_known(self) -> bool:
        return scale_known(self.citation.quote, self.mention)


@dataclass(frozen=True)
class Row:
    label: str
    figures: tuple[Figure, ...]


@dataclass(frozen=True)
class Passage:
    citation: Citation
    figures: tuple[Figure, ...]
    rows: tuple[Row, ...]


def _clean(text: str) -> str:
    """A label as the answer may show it: one line, no markup, footnotes or scale notes."""
    text = _SCALE_NOTE.sub("", text)
    while (shorter := _FOOTNOTE.sub("", text)) != text:
        text = shorter
    return " ".join(_UNSAFE.sub(" ", text).split()).strip(" .,:;-")[:MAX_LABEL_CHARS].rstrip()


def _cells(line: str, start: int) -> list[tuple[int, str]]:
    cells: list[tuple[int, str]] = []
    cursor = 0
    for match in [*_PIPE.finditer(line), None]:
        end = match.start() if match else len(line)
        cells.append((start + cursor, line[cursor:end]))
        cursor = match.end() if match else end
    if line.lstrip().startswith("|"):
        cells = cells[1:]
    if line.rstrip().endswith("|") and cells:
        cells = cells[:-1]
    return cells


class _Reader:
    def __init__(self, citation: Citation, question: str, company: str) -> None:
        self.citation = citation
        self.company = _clean(company)
        self.metrics = find_metrics(question)
        self.mentions = [m for m in evidence_numbers(citation) if m.value and not m.year_like]
        self.starts = [m.core_start for m in self.mentions]
        self.figures: list[Figure] = []
        self.rows: list[Row] = []

    def read(self) -> Passage:
        table = -1
        block: list[list[tuple[int, str]]] = []
        position = 0
        for line in [*self.citation.quote.splitlines(keepends=True), ""]:
            body = line.rstrip("\r\n")
            if len(_PIPE.findall(body)) and body.strip():
                block.append(_cells(body, position))
            elif block:
                table += 1
                self._table(block, table)
                block = []
            if body.strip() and not block and not _REPLY.search(body):
                self._prose(body, position)
            position += len(line)
        return Passage(self.citation, tuple(self.figures), tuple(self.rows))

    def _inside(self, start: int, end: int) -> list[NumberMention]:
        return self.mentions[bisect_left(self.starts, start) : bisect_left(self.starts, end)]

    def _table(self, block: Sequence[list[tuple[int, str]]], table: int) -> None:
        headers: dict[int, str] = {}
        section = ""
        started = False
        for number, cells in enumerate(block):
            if all(_RULE.fullmatch(cell) or not cell.strip() for _, cell in cells):
                continue
            values = [
                (column, mention)
                for column, (start, cell) in enumerate(cells)
                if column
                for mention in self._inside(start, start + len(cell))
            ]
            filled = [column for column, (_, cell) in enumerate(cells) if cell.strip()]
            if not values and filled == [0] and not _SPAN.search(cells[0][1]):
                section = _clean(cells[0][1])
                continue
            if not values:
                if started:  # A second header inside the block replaces the first.
                    headers, started = {}, False
                for column in filled:
                    headers[column] = f"{headers.get(column, '')} {cells[column][1].strip()}"
                continue
            started = True
            label, period = _clean(cells[0][1]), ""
            if find_years(label) and not find_metrics(label) and len(_LETTERS.findall(label)) < 4:
                label, period = "", label  # "2024 | $ 44": the year names the row.
            elif section and not find_metrics(label):
                label = f"{section}: {label}" if label else section
            row = [
                Figure(
                    self.citation,
                    mention,
                    label or _clean(headers.get(column, "")),
                    period or self._period(headers.get(column, "")),
                    _clean(headers.get(column, "")),
                    (table, number),
                    company=self.company,
                )
                for column, mention in values
            ]
            self.figures.extend(row)
            if label:
                self.rows.append(Row(_clean(cells[0][1]), tuple(row)))

    @staticmethod
    def _period(header: str) -> str:
        return _clean(header) if find_years(header) else ""

    def _prose(self, body: str, start: int) -> None:
        cursor = 0
        for sentence in _SENTENCE.split(body):
            begin = body.find(sentence, cursor)
            cursor = begin + len(sentence)
            offset = start + begin
            label = self._measure(sentence)
            cuts = [0, *(m.end() for m in _CLAUSE.finditer(sentence)), len(sentence)]
            inside = self._inside(offset, offset + len(sentence))
            periods = [""] * len(cuts)
            if inside and "respectively" not in sentence:
                periods = [self._clause_period(sentence, cuts, i) for i in range(len(cuts) - 1)]
            for mention in inside:
                period = periods[bisect_right(cuts, mention.core_start - offset) - 1]
                # "Revenue increased by 20 percent" does not make revenue 20 percent.
                named = label if mention.unit not in PERCENT_UNITS or _RATE.search(label) else ""
                self.figures.append(
                    Figure(
                        self.citation,
                        mention,
                        named,
                        period,
                        place=(-1, offset),
                        sentence=sentence.strip(),
                        company=self.company,
                    )
                )

    def _measure(self, sentence: str) -> str:
        """The one metric a sentence is about, in its own words, if the question asks for it."""
        found = find_metrics(sentence)
        if len(found) != 1 or found[0] not in self.metrics:
            return ""
        lowered = sentence.lower()
        return max((form for form in METRICS[found[0]] if form in lowered), key=len, default="")

    @staticmethod
    def _clause_period(sentence: str, cuts: Sequence[int], index: int) -> str:
        years = find_years(sentence[cuts[index] : cuts[index + 1]])
        if not years and index:
            lead = sentence[cuts[index - 1] : cuts[index]]
            years = find_years(lead) if _PERIOD_LEAD.fullmatch(lead) else []
        return str(years[0]) if len(years) == 1 else ""


def read_passage(citation: Citation, question: str = "", company: str = "") -> Passage:
    return _Reader(citation, question, company).read()


def when(period: str) -> str:
    """The period as it follows a figure: " in 2024" or " (December 31, 2024)"."""
    if not period:
        return ""
    return f" in {period}" if _PLAIN_PERIOD.fullmatch(period) else f" ({period})"
