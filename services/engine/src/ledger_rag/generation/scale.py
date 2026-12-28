"""The scale a table, caption or column declares for its numbers.

Financial statements print ``391,035`` under "(in millions, except per share data)". Read
alone that cell is wrong by a factor of a million, so numbers inherit the declaration that
covers them:

* a caption or corner cell covers the table, a column header its column, a row label its row;
* percent, ratio, per-share, per-unit and count rows are never scaled by a caption; share
  counts follow their own declaration ("shares in thousands"), or stay unscaled when shares
  are excepted;
* years in header rows are labels, never amounts;
* a table cell without any declaration has an *unknown* scale. It is never assumed to be in
  base units: chunking may have separated the caption from the rows.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ledger_rag.generation.program import NumberMention

ScaleWord = Literal["thousand", "million", "billion", "trillion"]
RowKind = Literal["percent", "ratio", "per_share", "per_unit", "shares", "count"]
# base: as written. stated: the inherited word applies. either: a loose note is nearby, both
# readings are possible. unknown: nothing says what the number is counted in.
Basis = Literal["base", "stated", "either", "unknown"]

MULTIPLIERS: dict[ScaleWord, Decimal] = {
    "thousand": Decimal(10**3),
    "million": Decimal(10**6),
    "billion": Decimal(10**9),
    "trillion": Decimal(10**12),
}
_WORDS: dict[str, ScaleWord] = {
    "k": "thousand",
    "m": "million",
    "mm": "million",
    "mn": "million",
    "b": "billion",
    "bn": "billion",
    "000": "thousand",
    "000,000": "million",
}
_PLURAL = r"(?:thousands|millions|billions|trillions)"
_IN = re.compile(rf"\bin\s*(?:[a-z.$\u20ac\u00a3]+\s+){{0,3}}?({_PLURAL})\b", re.IGNORECASE)
_OF_MONEY = re.compile(
    rf"\b({_PLURAL})\s+of\s+(?:[a-z.]+\s+){{0,3}}?(?:dollars|usd|euros?|pounds|yen)\b",
    re.IGNORECASE,
)
_SYMBOL = re.compile(
    r"(?:US\$|[$\u20ac\u00a3\u00a5]|\b(?:USD|EUR|GBP|JPY)\b)\s*(?:in\s+)?['\u2019]?"
    r"(000,000|000|thousands?|millions?|billions?|mm|mn|bn|m|k|b)(?:['\u2019]?s)?(?![\w,.]*\d)\b",
    re.IGNORECASE,
)
_ZEROS = re.compile(r"^\W*['\u2019]?(000,000|000)['\u2019]?s?\b(?!\d)", re.IGNORECASE)
_LEADING = re.compile(rf"^\W*({_PLURAL})\b", re.IGNORECASE)
_PARENTHESIS = re.compile(r"\(([^()]{1,200})\)")
_EXCEPT = re.compile(r"\b(?:except|excluding|other than)\b", re.IGNORECASE)
_PER_SHARE = re.compile(
    r"\bper[\s-]+(?:[a-z]+[\s-]+){0,3}(?:shares?|units?|ads|adr)\b(?:\s+(?:data|amounts?|figures))?"
    r"|\bEPS\b",
    re.IGNORECASE,
)
# Money per something else (square foot, user, barrel) or a unit price: as written, whatever
# the caption says. "per the balance sheet" is not such a rate.
_PER_UNIT = re.compile(
    r"\bper[\s-]+(?!(?:the|above|below|note|books?|balance|consolidated|financial|gaap|"
    r"statements?|segments?|regions?|geograph\w+|categor\w+|divisions?|countr\w+|business|"
    r"years?|quarters?|months?|cent)\b)[a-z]"
    r"|\b(?:average|realized) (?:[a-z]+ ){0,2}prices?\b|\baverage daily rate\b"
    r"|\b(?:ARPU|ARPPU|RevPAR|ADR)\b",
    re.IGNORECASE,
)
_SHARE_SCALE = re.compile(
    rf"\bshares?\b[^.;|()]{{0,40}}?\bin\s+({_PLURAL})\b",
    re.IGNORECASE,
)
_WITH_MONEY = re.compile(r"(?:\$|\bdollars?|\bamounts?)\s*(?:and|&|,)\s*$", re.IGNORECASE)
_CURRENCIES = (
    (re.compile(r"\b(?:canadian|australian|hong kong|singapore|new zealand)\b", re.I), None),
    (re.compile(r"US\$|\$|\bdollars?\b|\bUSD\b", re.I), "USD"),
    (re.compile(r"\u20ac|\beuros?\b|\bEUR\b", re.I), "EUR"),
    (re.compile(r"\u00a3|\bsterling\b|\bGBP\b", re.I), "GBP"),
    (re.compile(r"\byen\b|\bJPY\b", re.I), "JPY"),
)
# "All dollar amounts are stated in thousands": a sentence about scale, not about homes.
_CUE = re.compile(
    r"\b(?:amounts?|dollars?|figures?|values?|tables?|numbers?|data|results|statements?|"
    r"presented|reported|expressed|stated|shown)\b",
    re.IGNORECASE,
)
_NOTE = re.compile(
    r"(?:note:?\s*)?(?:all\s+)?(?:dollars?|currency|monetary)?\s*(?:amounts?|figures|values|"
    r"numbers|dollars?)\b",
    re.IGNORECASE,
)
_EVERYWHERE = re.compile(r"\b(?:unless otherwise|all|tabular)\b", re.IGNORECASE)

_PERCENT = re.compile(r"%|\bpercent(?:ages?)?\b|\bpct\b", re.IGNORECASE)
_WRITTEN_PERCENT = re.compile(r"\d[\d.,/ ]*(?:%|percent\b)", re.IGNORECASE)
_RATIO = re.compile(
    r"\b(?:ratio|turnover|multiple|(?:tax|interest|discount|growth|exchange|coupon) rates?|"
    r"yield)\b\W*(?:\([^)]*\)\W*)?$",
    re.IGNORECASE,
)
_NOT_RATIO = re.compile(
    r"\b(?:effects?|impact|gains?|loss(?:es)?|changes?) (?:of|from|on|in)\b", re.IGNORECASE
)
_SHARES = re.compile(r"\bshares\b", re.IGNORECASE)
_SHARE_COUNT = re.compile(
    r"\b(?:number of|weighted|average|outstanding|authorized|issued|basic|diluted|used (?:in|to))\b"
    r"|^\W*(?:common |ordinary |diluted |basic )*shares\W*$",
    re.IGNORECASE,
)
_SHARE_MONEY = re.compile(
    r"\b(?:repurchases? of|purchases? of|issuance of|proceeds|value|cost|payable|sale of|price)\b",
    re.IGNORECASE,
)
_COUNT = re.compile(
    r"\bnumber of\b|\bheadcount\b|\((?:in )?(?:days|weeks|months|years)\)"
    r"|^\W*(?:(?:total|average|full[- ]time|active|paid|new|net) )*"
    r"(?:employees|customers|stores|locations|restaurants|subscribers|members|branches|"
    r"properties|hotels|rooms|aircraft|vehicles|days)\b",
    re.IGNORECASE,
)
_SECTION_ITEM = re.compile(
    r"\b(?:basic|diluted|continuing|discontinued|cumulative effect|net|as reported|pro forma|"
    r"class [a-c]|total)\b",
    re.IGNORECASE,
)
_SHARE_ITEM = re.compile(r"\b(?:basic|diluted|class [a-c])\b", re.IGNORECASE)
_PERIOD = re.compile(
    r"\b(?:years?|fiscal|quarters?|months?|weeks?|ended|ending|december|september|june|"
    r"march|as of)\b",
    re.IGNORECASE,
)
_PIPE = re.compile(r"(?<!\\)\|")
_RULE = re.compile(r"[\s:|=_+-]+")
_LETTERS = re.compile(r"[A-Za-z]{2,}")
_VERB = re.compile(
    r"\b(?:was|were|is|are|be|been|had|has|have|increased|decreased|grew|rose|fell|declined|"
    r"totall?ed|reported|compared|generated|recorded|reflects?|includes?|earned|paid|expects?)\b",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"[a-z\d%)][.!?](?:\s+[A-Z]|\s*$)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[$])")
_LINK = re.compile(r"\s*(?:,|(?:,\s*)?(?:and|or|to|through|versus|vs\.?)|[-\u2013])\s*", re.I)


@dataclass(frozen=True)
class Declaration:
    money: ScaleWord | None
    shares: ScaleWord | None = None
    shares_excepted: bool = False
    currency: str | None = None


@dataclass(frozen=True)
class _Found:
    start: int
    end: int
    declaration: Declaration


@dataclass(frozen=True)
class _Column:
    declaration: Declaration | None = None
    kind: RowKind | None = None


def _word(text: str) -> ScaleWord:
    key = text.lower().rstrip("s")
    return _WORDS.get(key, key)  # type: ignore[arg-type]


def _parse(text: str, *, bracketed: bool, standalone: bool) -> Declaration | None:
    """Declaration made by a parenthesis, a cell or a caption line, if any."""
    exception = _EXCEPT.search(text)
    head = text[: exception.start()] if exception else text
    tail = text[exception.end() :] if exception else ""
    shares: ScaleWord | None = None
    share = _SHARE_SCALE.search(text)
    if share:
        shares = _word(share.group(1))
        with_money = _WITH_MONEY.search(text[: share.start()])
        if share.start() < len(head) and not with_money:
            head = head[: share.start()] + head[share.end() :]
        tail = tail.replace(share.group(0), "")
    money = _IN.search(head) or _OF_MONEY.search(head)
    if money is None and (bracketed or standalone):
        money = _SYMBOL.search(head) or _ZEROS.search(head) or _LEADING.search(head)
    if money is None and shares is None:
        return None
    currency = next((code for pattern, code in _CURRENCIES if pattern.search(text)), None)
    return Declaration(
        money=_word(money.group(1)) if money else None,
        shares=shares,
        shares_excepted=bool(re.search(r"\bshares?\b", _PER_SHARE.sub("", tail), re.I)),
        currency=currency,
    )


def _declarations(text: str, offset: int, *, standalone: bool) -> list[_Found]:
    found = [
        _Found(offset + match.start(), offset + match.end(), declaration)
        for match in _PARENTHESIS.finditer(text)
        if (declaration := _parse(match.group(1), bracketed=True, standalone=False))
    ]
    if not found and standalone and (whole := _parse(text, bracketed=False, standalone=True)):
        found.append(_Found(offset, offset + len(text), whole))
    return found


def classify(label: str) -> RowKind | None:
    """What a row or column label says its numbers are, when they are not plain amounts."""
    if _SHARES.search(label) and not _SHARE_MONEY.search(label):
        before = _PER_SHARE.search(label)
        shares = _SHARES.search(label)
        if _SHARE_COUNT.search(label) and not (
            before and shares and before.start() < shares.start()
        ):
            return "shares"
    if _PER_SHARE.search(label):
        return "per_share"
    if _PERCENT.search(_WRITTEN_PERCENT.sub("", label)):
        return "percent"
    if _RATIO.search(label) and not _NOT_RATIO.search(label):
        return "ratio"
    if _PER_UNIT.search(label):
        return "per_unit"
    return "count" if _COUNT.search(label) else None


def _is_prose(line: str) -> bool:
    words = _LETTERS.findall(line)
    if len(words) >= 3 and _VERB.search(line):
        return True
    numbers = len(re.findall(r"\d[\d,.]*", line))
    if len(words) >= 5 and line.rstrip().rstrip("*_)]").endswith((".", "!", "?", ":", ";")):
        return True
    return len(words) >= 12 and len(words) >= 3 * numbers


class _Reader:
    """One pass over the lines of a passage, tracking the table each number sits in."""

    def __init__(self, text: str, mentions: Sequence["NumberMention"], title: str) -> None:
        self.text = text
        self.mentions = list(mentions)
        titled = _declarations(title, 0, standalone=True)
        self.default = titled[0].declaration if titled else None
        for match in re.finditer(r"[^\n]+", text):
            for sentence in _SENTENCE.split(match.group(0)):
                if self.default is None and _EVERYWHERE.search(sentence) and _CUE.search(sentence):
                    self.default = _parse(sentence, bracketed=False, standalone=False)
        self.caption = self.default
        self.declared = self.default is not None
        self.columns: dict[int, _Column] = {}
        self.years_seen = False
        self.data_seen = False
        self.in_pipes = False
        self.section: RowKind | None = None
        self.label = ""
        self.label_open = False
        self.row_declaration: Declaration | None = None

    def read(self) -> list["NumberMention"]:
        position = index = 0
        for line in self.text.splitlines(keepends=True):
            start, position = position, position + len(line)
            body = line.rstrip("\r\n")
            inside: list[int] = []
            while index < len(self.mentions) and self.mentions[index].core_start < position:
                inside.append(index)
                index += 1
            if not body.strip():
                self.in_pipes = False
                continue
            if _PIPE.search(body) and not (_VERB.search(body) and _SENTENCES.search(body)):
                self._pipe_row(body, start, inside)
            elif _is_prose(body):
                self._prose(body, start, inside)
            else:
                self._plain_row(body, start, inside)
        self._series()
        return self.mentions

    # --- tables ---------------------------------------------------------------------

    def _new_table(self) -> None:
        if self.data_seen:
            self.caption, self.declared = self.default, self.default is not None
        self.columns = {}
        self.years_seen = self.data_seen = False
        self.section = None
        self.label, self.label_open, self.row_declaration = "", False, None

    def _declare(self, declaration: Declaration) -> None:
        self.caption, self.declared = declaration, True

    def _pipe_row(self, body: str, start: int, inside: list[int]) -> None:
        if not self.in_pipes:
            if self.data_seen:
                self._new_table()
            self.columns, self.years_seen, self.section = {}, False, None
            self.in_pipes = True
        if _RULE.fullmatch(body):
            return
        cells: list[tuple[int, str]] = []
        cursor = 0
        for match in [*_PIPE.finditer(body), None]:
            end = match.start() if match else len(body)
            cells.append((start + cursor, body[cursor:end]))
            cursor = match.end() if match else end
        if body.lstrip().startswith("|"):
            cells = cells[1:]
        if body.rstrip().endswith("|") and cells:
            cells = cells[:-1]
        by_cell: dict[int, list[int]] = {}
        for index in inside:
            core = self.mentions[index].core_start
            for number, (offset, cell) in enumerate(cells):
                if offset <= core < offset + len(cell):
                    by_cell.setdefault(number, []).append(index)
        data = {
            number: indexes
            for number, indexes in by_cell.items()
            if self._is_value(cells[number][1], indexes)
        }
        years = bool(data) and all(
            self.mentions[index].year_like for indexes in data.values() for index in indexes
        )
        if len(data) > 1 and all(self.mentions[index].year_like for index in data.get(0, [])):
            data.pop(0, None)  # "2019 | $ 44": the year labels the row.
        label = "" if 0 in data else cells[0][1]
        if not data or (years and self._heads_years(label)):
            self._header(cells, years)
            return
        self.data_seen = True
        row = _declarations(label, cells[0][0], standalone=False) or _declarations(
            cells[-1][1], cells[-1][0], standalone=False
        )
        kind = self._row_kind(label, [i for indexes in data.values() for i in indexes])
        currencies = {
            token
            for indexes in data.values()
            for i in indexes
            if (token := self.mentions[i].currency)
        }
        row_currency = next(iter(currencies)) if len(currencies) == 1 else None
        for number, indexes in by_cell.items():
            if number not in data:
                self._prose(cells[number][1], cells[number][0], indexes)
                continue
            column = self.columns.get(number, _Column())
            own = _declarations(cells[number][1], cells[number][0], standalone=False)
            stated = (own or row)[0].declaration if own or row else None
            for index in indexes:
                self._cell(index, kind or column.kind, stated, column.declaration, row_currency)

    def _heads_years(self, label: str) -> bool:
        """Whether a row of years is a header ("| | 2024 | 2023 |") and not reported values."""
        if not _LETTERS.search(label):
            return not self.label or bool(_PERIOD.search(self.label)) or self.in_pipes
        return bool(_PERIOD.search(label)) or not (self.years_seen or self.data_seen)

    def _is_value(self, cell: str, indexes: list[int]) -> bool:
        """A cell holding only a value, not words that happen to contain a digit."""
        rest = cell
        for index in indexes:
            rest = rest.replace(self.mentions[index].text, " ", 1)
        words = _LETTERS.findall(_PARENTHESIS.sub(" ", rest))
        return all(len(word) == 3 and word.isupper() for word in words)  # "120 USD"

    def _header(self, cells: list[tuple[int, str]], years: bool) -> None:
        self.years_seen = self.years_seen or years
        filled = [(number, cell) for number, (_, cell) in enumerate(cells) if cell.strip()]
        described: dict[int, _Column] = {}
        for number, cell in filled:
            found = _declarations(cell, 0, standalone=number == 0 or len(cell) <= 40)
            described[number] = _Column(
                found[0].declaration if found else None, classify(cell) if number else None
            )
        spanning = [number for number, column in described.items() if column.declaration]
        others = [n for n, column in described.items() if column.kind and n not in spanning]
        if len(filled) == 1:
            label = filled[0][1]
            self.section = classify(label)
            self.label = label
        for number in spanning:
            declaration = described[number].declaration
            bare = _PARENTHESIS.sub("", cells[number][1])
            pure = not _LETTERS.search(bare) or bool(_parse(bare, bracketed=False, standalone=True))
            if declaration and (number == 0 or (pure and len(spanning) == 1 and not others)):
                self._declare(declaration)
        for number, column in described.items():
            if number and (column.declaration or column.kind):
                old = self.columns.get(number, _Column())
                self.columns[number] = _Column(
                    column.declaration or old.declaration, column.kind or old.kind
                )

    def _plain_row(self, body: str, start: int, inside: list[int]) -> None:
        """A caption, a label or values of a table laid out without pipes."""
        numbers = [i for i in inside if not self.mentions[i].year_like]
        first = self.mentions[inside[0]].start - start if inside else len(body)
        label = body[:first]
        found = _declarations(body, start, standalone=len(body) <= 120)
        covered = [f for f in found if all(self.mentions[i].start >= f.end for i in numbers)]
        words = bool(_LETTERS.search(label))
        if found and not numbers:
            rest = _PARENTHESIS.sub("", body)
            if self.declared and self.data_seen and _LETTERS.search(rest):
                self._set_label(body, found[0].declaration)  # "Subscribers (in thousands)"
            else:
                self._new_table()
                self._declare(found[0].declaration)
                self._set_label(rest, None)
            self.years_seen = self.years_seen or bool(inside)
            return
        if not inside:
            self._set_label(body, None)
            return
        if not numbers and self._heads_years(label):
            self.years_seen = True
            return
        if words:
            self._set_label(label, covered[0].declaration if covered else None)
        self.label_open = False
        kind = self._row_kind(self.label, inside)
        if not (self.row_declaration or self.caption) and len(numbers) == 1 and words:
            self._prose(body, start, inside)  # "Cash: $500" in a note is not a table.
            return
        self.data_seen = True
        for index in inside:
            self._cell(index, kind, self.row_declaration, None, None)

    def _set_label(self, label: str, declaration: Declaration | None) -> None:
        if self.label_open:
            self.section = classify(self.label)
        self.label, self.label_open, self.row_declaration = label, True, declaration

    def _row_kind(self, label: str, indexes: list[int]) -> RowKind | None:
        kind = classify(label)
        if kind is not None:
            return kind
        if self.section == "shares" and _SHARE_ITEM.search(label):
            return "shares"
        if (
            self.section == "per_share"
            and _SECTION_ITEM.search(label)
            and all(abs(self.mentions[index].value) < 1000 for index in indexes)
        ):
            return "per_share"
        self.section = None
        values = [self.mentions[index] for index in indexes]
        if re.search(r"\bmargin\W*$", label, re.IGNORECASE) and all(
            abs(value.value) <= 100 and value.decimals and not value.currency for value in values
        ):
            return "percent"
        return None

    def _cell(
        self,
        index: int,
        kind: RowKind | None,
        row: Declaration | None,
        column: Declaration | None,
        currency: str | None,
    ) -> None:
        """Apply the row or column declaration, else the caption, to one table number."""
        mention = self.mentions[index]
        local = row or column
        declaration = local or self.caption
        if mention.scale != 1 or mention.unit not in {None, "currency"}:
            # "(4.8%)" is a remark in a sentence, but alone in a cell it is a negative.
            pipe = self.text.rfind("|", 0, mention.start)
            alone = pipe >= 0 and not self.text[pipe + 1 : mention.start].strip(" ")
            negative = alone and mention.text.startswith("(")
            value = -abs(mention.value) if negative else mention.value
            self.mentions[index] = replace(mention, cell=True, value=value)
            return
        if declaration and declaration.currency and kind in {None, "per_share", "per_unit"}:
            currency = currency or declaration.currency
        updated = replace(mention, cell=True, row_kind=kind, table_currency=currency)
        word = declaration.money if declaration else None
        if kind == "percent" and mention.unit is None:
            updated = replace(updated, unit="percent")
        elif kind == "shares" and declaration:
            word = declaration.shares or (None if declaration.shares_excepted else word)
            if word:
                updated = replace(updated, basis="stated", inherited=word)
        elif kind == "shares":
            updated = replace(updated, basis="unknown")
        elif (kind == "count" and local and word) or (kind == "per_unit" and row and row.money):
            # "Subscribers (in thousands)", "Revenue per employee (in thousands)"
            updated = replace(updated, basis="stated", inherited=word)
        elif kind is None and mention.value != 0:
            updated = (
                replace(updated, basis="stated", inherited=word)
                if word
                else replace(updated, basis="unknown")
            )
        self.mentions[index] = updated

    # --- prose ----------------------------------------------------------------------

    def _prose(self, body: str, start: int, inside: list[int]) -> None:
        if not self.in_pipes:
            if self.data_seen:
                self._new_table()
        cursor = 0
        for sentence in _SENTENCE.split(body):
            begin = body.find(sentence, cursor)
            cursor = begin + len(sentence)
            found = _declarations(sentence, start + begin, standalone=False)
            if not found and _CUE.search(sentence):
                cue = _parse(sentence, bracketed=False, standalone=False)
                if cue:
                    found = [_Found(start + begin, start + cursor, cue)]
            for index in inside:
                mention = self.mentions[index]
                if not start + begin <= mention.core_start < start + cursor:
                    continue
                if mention.scale != 1 or mention.unit not in {None, "currency"}:
                    continue
                near = next(
                    (
                        item
                        for item in found
                        if mention.end <= item.start
                        and not self.text[mention.end : item.start].strip()
                    ),
                    None,
                )
                word = (near or found[0]).declaration.money if found else None
                if word and not mention.year_like:
                    self.mentions[index] = replace(
                        mention, basis="stated" if near else "either", inherited=word
                    )
                elif mention.currency is None and mention.value != 0:
                    self.mentions[index] = replace(mention, basis="unknown")
            if found and not self.in_pipes:
                self._declare(found[-1].declaration)

    def _series(self) -> None:
        """ "from $120 to $150 million": the scale word covers the whole series."""
        for index in range(len(self.mentions) - 2, -1, -1):
            mention, following = self.mentions[index], self.mentions[index + 1]
            stated = following.scale_word or following.inherited
            word = next((item for item in MULTIPLIERS if item == stated), None)
            if (
                word is not None
                and following.basis in {"base", "stated"}
                and mention.scale == 1
                and mention.basis in {"base", "unknown"}
                and not mention.cell
                and not mention.year_like
                and mention.unit == following.unit
                and mention.currency == following.currency
                and abs(mention.value) < 1000
                and _LINK.fullmatch(self.text, mention.end, following.start)
            ):
                self.mentions[index] = replace(mention, basis="stated", inherited=word)


def annotate(
    text: str, mentions: Sequence["NumberMention"], title: str = ""
) -> list["NumberMention"]:
    """``mentions`` of ``text`` with the scale its tables and captions declare for them."""
    return _Reader(text, mentions, title).read()


def scale_note(mentions: Sequence["NumberMention"]) -> str | None:
    """What to tell the model about the table numbers of a passage; None without a table."""
    cells = [
        mention
        for mention in mentions
        if mention.cell and mention.row_kind in {None, "shares"} and mention.value != 0
    ]
    scaled = {
        mention.inherited or ""
        for mention in cells
        if mention.scale == 1
        and mention.unit in {None, "currency"}
        and mention.basis in {"stated", "unknown"}
    }
    if not scaled:
        return None
    if scaled == {""}:
        return "not stated"
    words = [f"{word}s" for word in MULTIPLIERS if word in scaled]
    if "" in scaled:
        words.append("not stated")
    if len(words) > 1:
        return "varies by row or column: " + ", ".join(words)
    return f"{words[0]} (not per-share, per-unit, percent or count rows)"


def is_scale_note(text: str) -> bool:
    """Whether ``text`` only declares a scale ("(in millions)", "All amounts in thousands.")."""
    if len(text) > 160 or re.search(r"\d", _ZEROS.sub("", text)):
        return False
    bare = text.strip().rstrip(".:")
    inner = bare[1:-1] if bare.startswith("(") and bare.endswith(")") else bare
    if _parse(inner, bracketed=True, standalone=True) is None:
        return False
    return len(_LETTERS.findall(inner)) <= 4 or bool(_CUE.search(inner) and _NOTE.match(inner))


def note_scale(text: str) -> ScaleWord | None:
    """The scale of amounts that a scale note declares."""
    note = _parse(text.strip(" ()."), bracketed=True, standalone=True)
    return note.money if note else None


def question_scale(question: str) -> ScaleWord | None:
    """The scale a question asks for ("in USD millions"), if it names exactly one."""
    words = {_word(match.group(1)) for match in _IN.finditer(question)}
    return words.pop() if len(words) == 1 else None
