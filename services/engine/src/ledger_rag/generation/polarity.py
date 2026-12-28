"""Whether the words around a number put it above or below zero.

Filings and answers write one amount in many ways: ``(1,234)`` in a net income row, "a net loss
of 1,234", "negative 1,234". Verification compares magnitudes, so without this a loss could be
reported as a profit. ``polarity`` reads the sign only where the wording settles it:

* a signed quantity (net income, cash flow, margin, growth) has the sign it is written with;
* a loss, deficit or outflow is below zero, however it is printed;
* "decreased by", "a decline of", "5% lower" make a change negative, "to" and "from" do not;
* parentheses around costs and other outlays are layout and settle nothing.

Everything else is 0, which contradicts nothing: correct wording must never be rejected.
"""

import re

from ledger_rag.generation.program import NumberMention

_PERCENT = frozenset({"percent", "percentage_points", "bps"})
_SENTENCE_START = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z(\[$])|\n")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
# Nouns inside these name something else than the sign of the amount.
_NEUTRAL = re.compile(
    r"\bincome tax(?:es)?\b|\btax(?:es)? on (?:income|earnings)\b|\bincome statements?\b"
    r"|\b(?:allowances?|provisions?|reserves?) for (?:[a-z]+ ){0,3}loss(?:es)?\b"
    r"|\bloss(?:es)? and loss\b|\bloss adjustment\b|\bprofit[- ]sharing\b|\bretained earnings\b"
    r"|\b(?:costs?|expenses?|price|tax|headcount) (?:reductions?|increases?|cuts?)\b"
    r"|\b(?:lower|higher) (?:[a-z]+ )?(?:costs?|expenses?|tax(?:es)?|prices?)\b"
    r"|\bfixed income\b|\bnet of\b|\bmade up\b|\bmakes up\b|\bmake up\b",
    re.I,
)
# "expense (benefit)", "(increase) decrease": the sign counts the other way round.
_REVERSED = re.compile(r"\((?:income|gains?|benefits?|profits?|increases?|provided)[^()]*\)", re.I)
_ALTERNATIVE = re.compile(
    r"\((?:loss(?:es)?|deficit|decreases?|declines?|used(?: in| by| for)?|outflows?|expenses?)\)",
    re.I,
)
_LOSS = r"(?:loss(?:es)?|deficits?|shortfalls?|outflows?|cash used|used in|used cash|lost|losing)"
# A row of one of these is below zero when it is printed in parentheses.
_SIGNED = (
    r"(?:(?:net|operating|gross|comprehensive|segment|pre-?tax) (?:income|profits?|earnings)|"
    r"(?:income|earnings) (?:before|from|per)|profits?|earnings|EPS|EBITDA?|margins?|"
    r"cash flows?|provided by|growth|changes?|variance|returns?)"
)
_PROFIT = rf"(?:{_SIGNED}|income|gains?|surplus(?:es)?|inflows?|cash provided|earned)"
_RATE = r"(?:margins?|growth|changes?|variance|returns?)"
_DOWN = (
    r"(?:decreas(?:e[ds]?|ing)|declin(?:e[ds]?|ing)|fell|falls?|fallen|falling|drop(?:s|ped|ping)?|"
    r"reduc(?:e[ds]?|ing|tions?)|shr(?:ank|unk|inks?|inking)|contract(?:ed|ion)|down|lower(?:ed)?|"
    r"slipped|slid|plunged|tumbled)"
)
_UP = (
    r"(?:increas(?:e[ds]?|ing)|gr[eo]w(?:s|n|ing|th)?|rose|ris(?:e[sn]?|ing)|up|higher|climbed|"
    r"expan(?:ded|sion)|jumped|surged|advanced|gained)"
)
_AMOUNT = r"[$\u20ac\u00a3]?\d[\d.,]*(?:\s?%| (?:percent|thousand|million|billion|trillion)\b)?"
# Words between a change and its size, also over a first statement of it: "by $20 million, or".
_GAP = (
    r"(?:(?:,?\s+|\s*\()(?:by|of|an?|or|approximately|about|around|nearly|roughly|almost|over|just|"
    rf"only|some|more than|another|further|USD|EUR|GBP|{_AMOUNT})){{0,8}}[\s(~$\u20ac\u00a3,]*$"
)
_LINK = (
    r"(?:[\s(:$\u20ac\u00a3]+(?:of|was|were|is|are|be|at|to|for|in|the|an?|totall?ed|total|"
    r"amounted|reached|came|stood|reported|posted|recorded|about|approximately|nearly|around|"
    r"roughly|only|per|(?:basic|diluted|common|share)|fiscal|years?|quarter|(?:first|second|third|"
    r"fourth)|full|ended|narrowed|widened|decreased|increased|rose|fell|grew|declined|improved|"
    r"USD|EUR|GBP|(?:19|20)\d\d))*[\s(:$\u20ac\u00a3]*$"
)
_AFTER = (
    r"[\s)]*(?:(?:net|annual|annualized|year[- ]over[- ]year|yoy|sequential|organic|total)\s+)*"
)
_FLAGS = re.IGNORECASE
_MINUS_BEFORE = re.compile(r"\b(?:negative|minus)\b(?:[\s$]+[a-z-]+){0,5}[\s$]*$", _FLAGS)
_MOVED_BEFORE = re.compile(rf"\b(?:(?P<down>{_DOWN})|(?P<up>{_UP})){_GAP}", _FLAGS)
_MOVED_BY = re.compile(  # "decreased in 2024 by", "the decrease in net income was"
    rf"\b(?:(?P<down>{_DOWN})|(?P<up>{_UP}))\b(?:(?!\b(?:{_DOWN}|{_UP})\b)[^;])*?"
    rf"(?: by|(?<= in)(?: (?!(?:was|led|to|and|with|result\w*)\b)[\w'&-]+){{1,6}}? "
    rf"(?:of|was|is|totaled)){_GAP}",
    _FLAGS,
)
_MOVED_AFTER = re.compile(  # nouns and comparisons only: "costs of $5 million reduced profit"
    rf"{_AFTER}(?:(?P<down>decrease|decline|drop|fall|reduction|contraction|lower|down|less|below|"
    rf"worse)|(?P<up>increase|growth|rise|gain|expansion|higher|up|more|above))\b",
    _FLAGS,
)
_RATIO = re.compile(r"\bratio\b", _FLAGS)
_SPENT = re.compile(
    r"\b(?:used|consumed|absorbed|paid|spent)(?: about| approximately)?\s*$", _FLAGS
)
_LEVEL_AFTER = re.compile(
    rf"{_AFTER}(?:(?:of|in|a|operating|pre-?tax|quarterly)\s+)*"
    rf"(?:(?P<down>{_LOSS})|(?P<up>{_PROFIT}))\b",
    _FLAGS,
)
_LEVEL = re.compile(rf"\b(?:(?P<down>{_LOSS})|(?P<up>{_PROFIT}))\b", _FLAGS)
_LEVEL_RATE = re.compile(rf"\b(?:(?P<down>{_LOSS} margins?)|(?P<up>{_RATE}))\b", _FLAGS)
_ADJACENT = re.compile(_LINK, _FLAGS)
_WINDOW = 400  # characters of a sentence that are read, so that one endless line stays cheap


def polarity(text: str, mention: NumberMention) -> int:
    """-1 below zero, 1 above, 0 when the wording leaves it open."""
    if mention.value == 0 or mention.year_like:
        return 0
    line = text.rfind("\n", 0, mention.core_start) + 1
    row = text[line : min(mention.start, line + _WINDOW)].strip()
    if mention.cell and "|" in row:
        return _row(row.strip("|").split("|", 1)[0], mention.value < 0)
    near = max(line, mention.start - _WINDOW)
    start = max(
        (m.end() for m in _SENTENCE_START.finditer(text, near, mention.start)), default=near
    )
    end = _SENTENCE_END.search(text, mention.end, mention.end + _WINDOW)
    before = _blank(text[start : mention.start])
    after = _blank(text[mention.end : end.start() if end else mention.end + _WINDOW])
    if "(" in text[mention.start : mention.core_start] and mention.value < 0:
        return _row(before, negative=True)
    return _prose(before, after, mention)


def _blank(text: str) -> str:
    return _NEUTRAL.sub(lambda match: "_" * len(match[0]), text)


def _sign(match: re.Match[str]) -> int:
    return -1 if match["down"] else 1


def _row(label: str, negative: bool) -> int:
    """A number after its label, and whether parentheses or a minus make it negative."""
    label = _blank(label)
    written = -1 if negative else 1
    if _REVERSED.search(label):
        return 0
    if _ALTERNATIVE.search(label):
        return written  # "Net income (loss)", "provided by (used in)"
    if re.search(rf"\b(?:{_LOSS})\b", label, _FLAGS):
        return -1
    if re.search(rf"\b(?:{_DOWN})\b", label, _FLAGS):
        return -1
    if re.search(rf"\b{_SIGNED}\b", label, _FLAGS):
        return written
    # A gain or an increase printed as a negative is a reconciling item: "(Gain) on sale".
    return 0 if negative or not re.search(rf"\b(?:{_PROFIT}|{_UP})\b", label, _FLAGS) else 1


def _prose(before: str, after: str, mention: NumberMention) -> int:
    if _REVERSED.search(before) or _SPENT.search(before) or _RATIO.search(before):
        return 0
    if mention.value < 0 or _MINUS_BEFORE.search(before):
        return -1
    loss_before = re.search(rf"\b(?:{_LOSS})\b", _ALTERNATIVE.sub("", before), _FLAGS)
    moved = _MOVED_BEFORE.search(before) or _MOVED_AFTER.match(after) or _last(_MOVED_BY, before)
    if moved:
        # A smaller loss is an improvement: filings give that change either sign.
        return 0 if loss_before else _sign(moved)
    if mention.unit in _PERCENT:
        return _level(_LEVEL_RATE, before)
    if named := _LEVEL_AFTER.match(after):
        return _sign(named)
    return _level(_LEVEL, _ALTERNATIVE.sub(lambda match: " " * len(match[0]), before))


def _last(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    """The match that starts last: the change nearest to the number."""
    found = None
    position = 0
    while match := pattern.search(text, position):
        found, position = match, match.start() + 1
    return found


def _level(pattern: re.Pattern[str], before: str) -> int:
    """The sign of the quantity a number is the value of."""
    nouns = list(pattern.finditer(before))
    if not nouns:
        return 0
    if _ADJACENT.fullmatch(before, nouns[-1].end()):
        return _sign(nouns[-1])
    signs = {_sign(noun) for noun in nouns}
    return signs.pop() if len(signs) == 1 else 0
