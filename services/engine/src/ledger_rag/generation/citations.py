"""Citation markers and the blocks of an answer they cover.

One reading of an answer's structure is shared by citation validation, numeric verification
and citation coverage, so a layout is never accepted by one check and rejected by another:

* a paragraph, list or table block needs a marker;
* a lead-in ending with a colon belongs to the block it introduces, in either direction;
* a line holding only sources ("Source: [C1]") belongs to the block above it;
* plain headings ("Revenue by segment"), scale notes and fixed courtesy phrases state no facts
  and need no marker. A heading or closing line that says more is a claim like any other.
"""

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace

from ledger_rag.generation.scale import is_scale_note

MARKER = re.compile(r"\[(C[0-9]+)\]")
_ID = r"[Cc]\d{1,3}"
_IDS = rf"{_ID}(?:\s*(?:[,;/&\u2013-]|and)?\s*{_ID})*"
_LABEL = r"(?:(?:sources?|evidence|citations?|cite|refs?|see)\s*:?\s*)?"
_LINKED = re.compile(rf"\[\s*({_ID})\s*\]\([^()\s]*\)")
_FULLWIDTH = re.compile(rf"\u3010\s*{_LABEL}({_IDS})[^\u3011]{{0,40}}\u3011", re.IGNORECASE)
_BRACKETED = re.compile(rf"\[+\s*\^?{_LABEL}({_IDS})\s*\]+", re.IGNORECASE)
_ROUND = re.compile(rf"\(\s*{_LABEL}({_IDS})\s*\)", re.IGNORECASE)
_BARE_SOURCES = re.compile(
    rf"^([ \t>*_-]*(?:sources?|citations?|references?)\s*:[ \t*_]*)({_IDS})([ \t.*_]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_NUMERIC = re.compile(r"\[\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)\s*\]")

_BLANK = re.compile(r"\n[ \t]*\n")
_SENTENCE_END = re.compile(r"[.!?](?:[ \t]*\[C[0-9]+\])*(?=\s|$)")
_LIST_PREFIX = re.compile(r"[ \t]*(?:\d{1,2}[.)]|[-*\u2022])[ \t]+")
_LIST_OR_TABLE = re.compile(r"[ \t]*(?:\d{1,2}[.)][ \t]|[-*\u2022][ \t]|\|)")
_DECORATION = "*_ \t#>"
_SOURCE_ONLY = re.compile(r"\W*(?:(?:sources?|evidence|citations?|references?)\b\W*)?", re.I)
_HEADING = re.compile(r"[ \t]*#{1,6}[ \t]+[^\n]+|[ \t]*(\*\*|__)[^*_\n]+\1:?[ \t]*")
# A heading needs no citation only when it is a plain label made of these words, periods and
# names from the titles of the evidence. Anything else could state a fact.
_LABEL_WORDS = frozenset(
    """
    a an and as at by during for from in of on or per the to versus vs with
    answer overview summary background context analysis comparison breakdown calculation
    conclusion details detail discussion evidence explanation figures highlights information
    items key main method notes note other results short source sources steps table takeaway
    takeaways total totals trend trends
    annual consolidated fiscal fy months month quarter quarterly quarters period periods year
    years december march june september q1 q2 q3 q4 h1 h2
    average basic billions business businesses category categories change changes common company
    companies country diluted division geography geographic gross group market markets millions
    net non-gaap gaap operating organic operations product products quantity region regions
    segment segments thousands unit units
    amortization assets asset balance sheet borrowings capital cash debt deposits depreciation
    dividend dividends earnings ebit ebitda equity equivalents eps expenditure expenditures
    expense expenses flow flows financial financing goodwill growth guidance income inventory
    inventories investing investment investments interest leases leverage liabilities liability
    liquidity loans loss losses margin margins outlook payable performance position price prices
    pricing profit profitability provision rate rates ratio ratios receivable receivables
    resources return revenue revenues sales securities share shareholders shares statement
    statements stock stockholders tax taxes volume volumes working yield
    advertising administrative cost costs development general marketing research selling services
    service subscription subscriptions goods
    """.split()
)
# "ended" and "sold" only as parts of these labels; alone they would state something.
_LABEL_PHRASE = re.compile(
    r"\b(?:(?:years?|quarters?|months?|periods?) end(?:ed|ing)|(?:goods|products) sold)\b", re.I
)
_LABEL_TOKEN = re.compile(r"[^\W\d_][\w'\u2019-]*|(?:19|20)\d\d|\S")
_LABEL_PUNCTUATION = frozenset("&/,():.\u2013\u2014-")
_PERIOD_TOKEN = re.compile(r"(?:19|20)\d\d|fy(?:\d\d){1,2}", re.IGNORECASE)
_MORE = (
    r"(?:any |some |a )?(?:(?:other|more|further|additional|follow-up) )?"
    r"(?:questions?|details?|information|help|assistance|clarification|breakdown)"
    r"(?: (?:on|about|with) (?:this|these|it|that))?"
)
_WANT = r"(?:have|need|want|would like|'d like)"
_ADVICE = r"(?:financial|investment|legal|tax|accounting|professional)"
# Fixed phrases only: free text here would be an uncited, unchecked statement.
_COURTESY = re.compile(
    r"(?:sure|certainly|of course|absolutely|great question)"
    rf"|(?:please )?(?:let me know|feel free to ask)(?: if you {_WANT} {_MORE})?"
    r"|(?:i )?hope (?:this|that) helps"
    rf"|(?:would you like|do you want|do you need) {_MORE}"
    r"|(?:(?:please )?note(?: that)?|disclaimer)?[:\s]*(?:this|the)(?: (?:above|answer|"
    r"information|response))? (?:is not|does not constitute|should not be (?:considered|taken as)"
    rf"|is not intended as) {_ADVICE}(?:(?:, | or |, or | and ){_ADVICE})* advice",
    re.IGNORECASE,
)


def _expand(match: re.Match[str], group: int = 1) -> list[str]:
    ids = [int(number) for number in re.findall(r"\d+", match.group(group))]
    if len(ids) == 2 and re.search(r"\d\s*[\u2013-]", match.group(group)) and ids[0] < ids[1]:
        ids = list(range(ids[0], min(ids[1], ids[0] + 20) + 1))
    return [f"C{number}" for number in ids]


def _joined(ids: list[str]) -> str:
    return "".join(f"[{identifier}]" for identifier in ids)


def normalize_markers(content: str, known: Collection[str]) -> str:
    """Rewrite equivalent spellings ("[C1, C2]", "[c1]", "(C1)", "\u3010C1\u3011") as ``[C1]``.

    Spellings that also occur in ordinary text, such as ``(C1)`` or ``[1]``, count only when
    they name evidence that exists. Nothing is added: an unknown id stays unknown.
    """
    for pattern in (_LINKED, _FULLWIDTH, _BRACKETED):
        content = pattern.sub(lambda match: _joined(_expand(match)), content)

    def if_known(match: re.Match[str]) -> str:
        ids = _expand(match)
        return _joined(ids) if set(ids) <= set(known) else match.group(0)

    content = _ROUND.sub(if_known, content)
    content = _BARE_SOURCES.sub(
        lambda match: match.group(1) + _joined(_expand(match, 2)) + match.group(3), content
    )
    if not MARKER.search(content):
        content = _NUMERIC.sub(if_known, content)
    return content


@dataclass(frozen=True)
class Block:
    start: int
    text: str
    citation_ids: frozenset[str]
    # Whether the block states something that needs a citation.
    claim: bool


@dataclass(frozen=True)
class Segment:
    text: str
    citation_ids: frozenset[str]
    direct: bool
    start: int = 0


def _bare(text: str) -> str:
    return MARKER.sub("", text).strip(_DECORATION + "\n")


def label_names(titles: Iterable[str]) -> frozenset[str]:
    """Words of the evidence titles, which a heading may use ("**Aurora Holdings**")."""
    return frozenset(
        word.lower() for title in titles for word in re.findall(r"[^\W\d_][\w'\u2019-]*", title)
    )


def _is_label(heading: str, names: Collection[str]) -> bool:
    """Whether a heading only names a topic, so that it cannot state an unchecked fact."""
    text = re.sub(
        r"\(([^()]*)\)", lambda m: "" if is_scale_note(m.group(0)) else m.group(0), heading
    )
    text = _LABEL_PHRASE.sub("", text)
    return all(
        token in _LABEL_PUNCTUATION
        or _PERIOD_TOKEN.fullmatch(token)
        or (word := token.lower()) in _LABEL_WORDS
        or word in names
        for token in _LABEL_TOKEN.findall(text)
    )


def _is_claim(text: str, names: Collection[str]) -> bool:
    bare = _bare(text)
    if not re.search(r"\w", bare):
        return False
    if _HEADING.fullmatch(text.strip("\n")) and _is_label(bare, names):
        return False
    return not (is_scale_note(bare) or _COURTESY.fullmatch(bare.rstrip(".!?")))


def blocks(content: str, names: Collection[str] = ()) -> list[Block]:
    """Blank-line separated blocks with the citations that cover each of them."""
    result: list[Block] = []
    start = 0
    for match in [*_BLANK.finditer(content), None]:
        end = match.start() if match else len(content)
        text = content[start:end]
        if text.strip():
            result.append(
                Block(start, text, frozenset(MARKER.findall(text)), _is_claim(text, names))
            )
        start = match.end() if match else end
    for index, block in enumerate(result):  # "Source: [C1]" cites the block above it.
        if index and block.citation_ids and _SOURCE_ONLY.fullmatch(_bare(block.text)):
            above = result[index - 1]
            if not above.citation_ids:
                result[index - 1] = replace(above, citation_ids=block.citation_ids)
    for index, block in enumerate(result[:-1]):
        if not _bare(block.text).endswith(":"):
            continue
        if block.citation_ids:
            for later in range(index + 1, len(result)):
                following = result[later]
                if following.citation_ids or not _LIST_OR_TABLE.match(following.text):
                    break
                result[later] = replace(following, citation_ids=block.citation_ids)
        else:
            result[index] = replace(block, citation_ids=result[index + 1].citation_ids)
    return result


def segments(content: str, names: Collection[str] = ()) -> list[Segment]:
    """Sentences and lines; each inherits the citations of its block if it has none."""
    result: list[Segment] = []
    for block in blocks(content, names):
        if not block.claim:
            continue
        offset = block.start
        for line in block.text.splitlines(keepends=True):
            start = 0
            pieces = []
            prefix = _LIST_PREFIX.match(line)
            for match in _SENTENCE_END.finditer(line, prefix.end() if prefix else 0):
                pieces.append((start, line[start : match.end()]))
                start = match.end()
            pieces.append((start, line[start:].rstrip("\r\n")))
            for position, piece in pieces:
                if not re.search(r"\w", MARKER.sub("", piece)):
                    continue
                own = frozenset(MARKER.findall(piece))
                result.append(
                    Segment(piece, own or block.citation_ids, bool(own), offset + position)
                )
            offset += len(line)
    return result


def citation_coverage(content: str, names: Collection[str] = ()) -> float | None:
    parts = segments(content, names)
    if not parts:
        return None
    return round(sum(part.direct for part in parts) / len(parts), 4)
