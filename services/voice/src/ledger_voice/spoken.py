"""Deterministic rendering of a validated answer into text that is safe to speak.

Accounting notation becomes words ("(2.8)%" is "negative 2.8 percent"), tables and lists
become sentences and citation markers disappear. Only words are added or reordered: every
number keeps the digits it arrived with, its sign and its scale. A table's "in millions"
is said once before its rows. Where a parenthesis could be a remark or a negative, the
reading that keeps the minus wins, except for "(25%)" or "($5 million)" inside a sentence.
"""

import calendar
import re
from functools import partial

_CITATIONS = re.compile(r"\s*\[C\d+(?:\s*,\s*C?\d+)*\]")
# Markdown that carries no meaning when spoken. Comparison and approximation signs do
# carry meaning ("> 20%", "~5%"), so they become words instead of being dropped.
_BLOCK_MARKUP = re.compile(r"(?m)^[ \t]*(?:#{1,6}|>+(?![ \t]*[\d$€£¥.]))[ \t]+")
_LIST_ITEM = re.compile(r"(?m)^[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+(\S.*?)[ \t]*$")
_MARKUP = re.compile(r"[*_#`]+|~~")
# A table and the line directly above it, which may declare its units.
_TABLE = re.compile(
    r"(?m)(?:^(?P<caption>(?![ \t]*\|).*\S)[ \t]*\n(?:[ \t]*\n)?)?"
    r"(?P<rows>(?:^[ \t]*\|.*\|[ \t]*$\n?)+)"
)
_SEPARATOR = re.compile(r"[\s|:\-]+")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?])(?!\d)")

_CURRENCIES = {
    "US$": "US dollars",
    "$": "dollars",
    "€": "euros",
    "£": "pounds",
    "¥": "yen",
    "₹": "rupees",
    "USD": "US dollars",
    "EUR": "euros",
    "GBP": "pounds",
    "JPY": "yen",
    "INR": "rupees",
    "CHF": "Swiss francs",
    "CAD": "Canadian dollars",
    "C$": "Canadian dollars",
    "A$": "Australian dollars",
    "HK$": "Hong Kong dollars",
    "NZ$": "New Zealand dollars",
    "S$": "Singapore dollars",
}
_SCALES = {
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "mn": "million",
    "mm": "million",
    "million": "million",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "t": "trillion",
    "tn": "trillion",
    "trillion": "trillion",
}
_CODE = r"(?:USD|EUR|GBP|JPY|INR|CHF|CAD)"
_CUR = rf"(?:(?:\bUS|\bHK|\bNZ|\b[CAS])\$|[$€£¥₹]|\b{_CODE}(?![A-Za-z]))"
_NUM = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
# A single letter is a scale only after a currency or when unmistakable (see _render).
_SCALE = (
    r"(?:[\s-]?(?i:thousand|million|billion|trillion)\b"
    r"|\s?(?:(?i:mm|mn|bn|tn)(?![A-Za-z0-9])|[KkMmBbTt](?![A-Za-z0-9&'’-])))"
)
_UNIT = r"(?:\s?%|\s?(?:bps|bp)\b|x(?![A-Za-z0-9]))"
_SIGN = r"[-−+]"


def _amount_pattern(p: str) -> str:
    return (
        rf"(?P<{p}sign>{_SIGN})?(?:(?P<{p}cur>{_CUR})\s?)?(?P<{p}sign2>[-−](?=\d))?"
        rf"(?P<{p}num>{_NUM})(?P<{p}scale>{_SCALE})?(?P<{p}unit>{_UNIT})?"
        rf"(?:\s(?P<{p}code>{_CODE})(?![A-Za-z]))?"
    )


_AMOUNT = re.compile(rf"(?<![\w.,])(?<!\d[-−+]){_amount_pattern('')}")
_RANGE = re.compile(
    rf"(?<![\w.,\-]){_amount_pattern('a')}(?P<dash>\s?[–—]\s?|\s-\s|-)(?=[-−]?(?:{_CUR})?\.?\d)"
    rf"{_amount_pattern('b')}(?![\d]|[.,]\d|[-−]\d)"  # not part of a code: "606-10-25"
)
_PARENTHESES = re.compile(
    rf"(?P<pre>(?<![\w.%)])[-−])?(?:(?P<cur>{_CUR})\s?)?\(\s?(?P<sign>{_SIGN})?"
    rf"(?:(?P<cur2>{_CUR})\s?)?(?P<sign2>[-−])?(?P<num>{_NUM})(?P<scale>{_SCALE})?"
    rf"(?P<inner>{_UNIT})?(?:\s(?P<code>{_CODE}))?\s?\)"
    rf"(?P<oscale>{_SCALE})?(?P<outer>{_UNIT})?"
)
# "was ($120 million)", "Net income: (3.2%)": the parenthesis is the value itself, so its
# brackets are a minus sign.
_VALUE_POSITION = re.compile(
    r"(?:\b(?:was|were|is|are|of|at|to|from|by|versus|vs\.?|than|lost|reported|recorded|"
    r"posted|generated|showed|became|totall?ed|and|or|with|about|approximately)|[:=,]"
    r"|(?:^|[,;:]\s*|\band\s+)(?:FY\s?|fiscal (?:year )?)?(?:19|20)\d\d)\s*$",
    re.IGNORECASE,
)
# After these a parenthesis can only be a remark: they are never below zero.
_NEVER_NEGATIVE = re.compile(r"\b(?:revenues?|sales|assets|debt|costs?|expenses?)\s*$", re.I)
_SENTENCE_START = re.compile(r"[.!?]\s")
_VERB = re.compile(
    r"\b(?:was|were|is|are|has|had|have|rose|fell|grew|reached|came|made|contributed|earned|"
    r"(?:increas|decreas|declin|improv|totall?|report|record|generat|dropp|climb|expand|"
    r"exceed|represent|account|show|jump|narrow|widen)(?:e[ds]?|s|ed))\b",
    re.IGNORECASE,
)
_PREVIOUS_AMOUNT = re.compile(
    rf"(?:(?P<cur>{_CUR})\s?)?{_NUM}(?P<scale>{_SCALE})?(?P<unit>{_UNIT})?"
    rf"(?:\s(?P<code>{_CODE}|(?:US )?dollars|euros|pounds|yen|rupees))?\s*$"
)
# A year or period before a parenthesis names it; it is not an amount it could gloss.
_AFTER_LABEL = re.compile(r"(?<![\d,.$€£¥₹])(?:19|20)\d\d\s*$")
_ENUMERATED = re.compile(r"\s+[A-Za-z]")
# One step of an expression such as "120 - 100 = 20".
_TERM = rf"(?:{_SIGN})?(?:(?:{_CUR})\s?)?(?:{_NUM})(?:{_SCALE})?(?:{_UNIT})?"
_EXPRESSION = re.compile(rf"(?<![\w.,]){_TERM}(?:\s*[-−+×÷/=–—]\s*{_TERM})+")
# Table units: "(in millions)", "$ in thousands", "USD bn", "($000s)".
_MONEY = rf"US\$|[$€£¥₹]|{_CODE}|(?:US )?dollars|euros|pounds|yen|rupees"
_DECLARATION = re.compile(
    r"(?i)(?:(?:all )?(?:amounts|figures|values)(?: are)?(?: shown| stated)? )?(?:in )?"
    rf"(?P<cur>{_MONEY})?\s?(?:in )?"
    r"(?P<scale>thousands?|millions?|billions?|trillions?|mm|mn|bn|tn|[kmb]|['’]?000s?)?"
    rf"(?: of (?P<cur2>{_MONEY}))?(?P<except>,? except [^()]*?)?[:.]?"
)
# A corner cell that speaks of units in a form _DECLARATION does not read.
_UNREAD_UNITS = re.compile(r"(?i)thousand|million|billion|crore|lakh|000|[$€£¥₹]")
# A footnote marker closing a row label or column header, not an amount.
_FOOTNOTE = re.compile(r"(?<=\S)\s*\(\d\)$")
_PER_UNIT = re.compile(r"(?i)\bper\b|\bEPS\b|ratio|margin|\brate\b|%|\d\s?x\b")
_ISO_DATE = re.compile(r"\b((?:19|20)\d\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_ORDINALS = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
_HALVES = {"1": "first", "2": "second"}
_SYMBOLS = (
    ("->", " to "),
    ("→", " to "),
    ("≥", " at least "),
    ("≤", " at most "),
    (">=", " at least "),
    ("<=", " at most "),
    (">", " more than "),
    ("<", " less than "),
    ("≈", " about "),
    ("~", " about "),
    ("±", " plus or minus "),
    ("=", " equals "),
    ("&", " and "),
)


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?:;" else f"{text}."


def _declared(text: str) -> tuple[str, str, str]:
    """The units a caption or header declares ("in millions of dollars"), any "except ..."
    clause, and the text without them."""
    for part in [*re.finditer(r"\s*\(([^()]*)\)", text), None]:
        body = (part[1] if part else text).strip()
        match = _DECLARATION.fullmatch(body)
        if not match:
            continue
        currency, scale = match["cur2"] or match["cur"], (match["scale"] or "").lower()
        # A lone letter or "millions" without a currency must not be a column's name.
        if not (currency or len(scale) > 1):
            continue
        words = []
        if scale:
            scale = "thousand" if "000" in scale else _SCALES.get(scale, scale.rstrip("s"))
            words.append(f"in {scale}s")
        if currency:
            name = _CURRENCIES.get(currency.upper(), currency)
            words.append(f"{'of' if words else 'in'} {name}")
        rest = text[: part.start()] + text[part.end() :] if part else ""
        return " ".join(words), (match["except"] or "").strip(" ,:"), rest.strip()
    return "", "", text


def _table(match: re.Match[str]) -> str:
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in match["rows"].splitlines()
        if not _SEPARATOR.fullmatch(line)
    ]
    caption = _MARKUP.sub("", match["caption"] or "").strip()
    units, exception, lead = _declared(caption)
    if units and lead:
        lead = f"{lead.rstrip(' :')}:"
    sentences = [_sentence(_inline(lead))] if lead else []
    if len(rows) < 2:
        cells = ", ".join(_inline(cell) for row in rows for cell in row if cell)
        return " ".join([*sentences, _sentence(cells)]) + " "
    header, body = rows[0], rows[1:]
    corner_units, corner_exception, _ = _declared(header[0])
    if not corner_units and _UNREAD_UNITS.search(header[0]):
        sentences.append(_sentence(_inline(header[0])))  # never drop a unit silently
    units, exception = corner_units or units, corner_exception or exception
    columns = [_declared(_FOOTNOTE.sub("", name)) for name in header[1:]]
    names = [_inline(name).strip(" ,") for _, _, name in columns]
    declared = {column[0] for column in columns}
    if not units and len(declared) == 1:
        units, exception = declared.pop(), columns[0][1] if columns else ""
    if units:
        if not exception and any(_PER_UNIT.search(c) for row in [header, *body] for c in row):
            exception = "excluding percentages, ratios and per-share or per-unit figures"
        sentences.append(_sentence(f"Amounts {units}{', ' if exception else ''}{exception}"))
    for name, (own, _, _) in zip(names, columns, strict=True):
        if own and own != units:
            sentences.append(_sentence(f"{name} {own}".strip()))
    for row in body:
        label_units, _, label = _declared(_FOOTNOTE.sub("", row[0]))
        label = _inline(f"{label}, {label_units}" if label_units else label)
        # Each cell is worded on its own, so a header such as "2024" cannot change it.
        worded = zip(names, (_inline(value).strip(" ,") for value in row[1:]), strict=False)
        values = ", ".join(f"{name} {value}".strip() for name, value in worded if value)
        sentences.append(_sentence(f"{label}: {values}" if label and values else label or values))
    return " ".join(sentences) + " "


def _is_gloss(match: re.Match[str], previous: re.Match[str]) -> bool:
    """Whether "(...)" restates the amount before it in another currency, scale or unit."""

    def money(value: str | None) -> str:
        return _CURRENCIES.get(value or "", value or "").removeprefix("US ")

    def scale(value: str | None) -> str:
        return _SCALES.get((value or "").strip(" -").lower(), "")

    cur, before_cur = (
        money(match["cur2"] or match["code"]),
        money(previous["code"] or previous["cur"]),
    )
    mine, theirs = scale(match["scale"]), scale(previous["scale"])
    percent = (match["inner"] or "").strip() == "%" and (previous["unit"] or "").strip() != "%"
    return bool(
        (cur and before_cur and cur != before_cur)
        or (mine and (theirs or before_cur) and mine != theirs)
        or (percent and (before_cur or theirs))
    )


def _is_aside(match: re.Match[str], before: str) -> bool:
    """Whether "(25%)" or "($150 million)" adds a figure to a sentence.

    Filings write negatives as "(1,234)", "$(120) million" or "(3.2)%". With the unit inside,
    brackets are ordinary punctuation, except where the parenthesis stands for the value
    itself or follows a bare row label.
    """
    if match["oscale"] or _VALUE_POSITION.search(before) or not before.strip():
        return False
    if not (match["cur2"] or match["code"] or match["inner"] or match["scale"]):
        return False
    if _NEVER_NEGATIVE.search(before):
        return True
    text = match.string
    start = max((m.end() for m in _SENTENCE_START.finditer(before)), default=0)
    end = _SENTENCE_START.search(text, match.end())
    sentence = text[start : match.start()] + text[match.end() : end.start() if end else None]
    stated = any(m["cur"] or m["scale"] for m in _AMOUNT.finditer(before, start))
    return stated or _VERB.search(sentence) is not None


def _parenthesised(match: re.Match[str]) -> str:
    """Accounting negatives get a minus sign; glosses such as "(USD 4.9bn)" stay positive."""
    before = match.string[: match.start()]
    outside, inside, num = match["cur"], match["cur2"], match["num"]
    unit = (match["inner"] or match["outer"] or "").strip()
    scale = match["scale"] or match["oscale"] or ""
    amount = f"{num}{scale}{' ' if unit.startswith('b') else ''}{unit}"
    code = f" {match['code']}" if match["code"] else ""
    body = f"{outside or inside or ''}{amount}{code}"
    decorated = body != num
    sign = match["sign"] or match["sign2"] or match["pre"]
    previous = None if _AFTER_LABEL.search(before) else _PREVIOUS_AMOUNT.search(before)
    if sign:
        negative = sign != "+"
        body = body if negative else f"+{body}"
    elif not decorated and re.fullmatch(r"(?:19|20)\d\d", num):
        negative = False
    elif outside or match["outer"]:
        negative = True
    elif not decorated and len(num) == 1 and _ENUMERATED.match(match.string, match.end()):
        return match.group()  # "(1) price": a list marker
    else:
        gloss = previous is not None and _is_gloss(match, previous)
        negative = not (gloss or _is_aside(match, before))
    if not negative:
        return body if sign else f", {body},"
    space = " " if before[-1:].isalnum() or before[-1:] in (".", ",", "%") else ""
    return f"{space}−{body}"


def _render(match: re.Match[str], prefix: str = "", currency: str | None = None) -> str:
    cur = match[f"{prefix}cur"] or currency
    num, raw_scale = match[f"{prefix}num"], match[f"{prefix}scale"] or ""
    unit = (match[f"{prefix}unit"] or "").strip()
    scale = raw_scale.strip(" -")
    # "3M" is a company and "5 m" may be metres: without a currency a single letter is only
    # a scale when it is attached, upper case and on a number of two or more digits.
    if len(scale) == 1 and not (cur or match[f"{prefix}code"]):
        if not (raw_scale == scale and scale.isupper() and len(num) > 1):
            return match.group()
    words = [num]
    sign = match[f"{prefix}sign"] or match[f"{prefix}sign2"]
    if sign:
        words.insert(0, "plus" if sign == "+" else "negative")
    if scale:
        words.append(_SCALES[scale.lower()])
    if unit == "%":
        words.append("percent")
    elif unit in ("bps", "bp"):
        words.append("basis points" if num != "1" else "basis point")
    elif unit == "x":
        words.append("times")
    code = match[f"{prefix}code"]
    currency_words = _CURRENCIES.get(code or cur or "")
    if currency_words:
        if num == "1" and not scale:
            currency_words = currency_words.removesuffix("s")
        words.append(currency_words)
    return " ".join(words)


def _range(match: re.Match[str]) -> str:
    cur = match["acur"] or match["bcur"]
    if match["dash"] != match["dash"].strip():  # spaced: the dash may only separate
        years = [
            bool(re.fullmatch(r"(?:19|20)\d\d", match[f"{end}num"]))
            and not any(match[f"{end}{part}"] for part in ("cur", "scale", "unit"))
            for end in "ab"
        ]
        units = (match["aunit"] or "").strip(), (match["bunit"] or "").strip()
        if years[0] != years[1] or (units[0] and units[0] != units[1]):
            return f"{_render(match, 'a')}, {_render(match, 'b')}"
    if match["ascale"] or match["aunit"]:
        return f"{_render(match, 'a', cur)} to {_render(match, 'b', cur)}"
    # "$5-7 million": scale and currency belong to both ends, so say them once.
    sign = match["asign"] or match["asign2"]
    low = f"{'negative ' if sign and sign != '+' else ''}{match['anum']}"
    return f"{low} to {_render(match, 'b', cur)}"


def _arithmetic(match: re.Match[str]) -> str:
    """A dash inside an equation or a longer sum is a minus, not a range."""
    expression = match.group()
    if "=" in expression or match.string[match.end() :].lstrip().startswith("="):
        dash = r"(?<=[\dKMBkmb%x])\s*[-−–—]\s*"
    elif re.search(r"[+×÷/]\s", expression) or len(re.findall(r"\s[-−–—]\s", expression)) > 1:
        dash = r"\s[-−–—]\s"
    else:
        return expression
    return re.sub(dash, " minus ", expression)


def _full_year(value: str) -> str:
    """Two-digit years pivot at 50: "99" is 1999, "24" is 2024."""
    if len(value) == 4:
        return value
    return f"{'19' if value >= '50' else '20'}{value}"


def _period(match: re.Match[str], kind: str) -> str:
    """ "Q4 FY23" or "4Q'23" becomes "fourth quarter of fiscal year 2023"."""
    names = _ORDINALS if kind == "quarter" else _HALVES
    words = f"{names[match[1] or match[2]]} {kind}"
    if year := match[4] or match[5]:
        words += f" of {'fiscal year ' if match[3] else ''}{_full_year(year)}"
    return words


def _labels(text: str) -> str:
    year = r"(?:19|20)?\d\d"
    label = r"(?:Q[1-4]|H[12]|FY\s?\d\d(?:\d\d)?)"
    text = re.sub(rf"\b({label})\s?[-–—]\s?(?={label}\b)", r"\1 to ", text)
    for letter, kind in (("Q", "quarter"), ("H", "half")):
        digits = "[1-4]" if letter == "Q" else "[12]"
        pattern = (
            rf"\b(?:{letter}({digits})|({digits}){letter})(?:\s?(FY)\s?({year})|\s?'?({year}))?\b"
        )
        text = re.sub(pattern, partial(_period, kind=kind), text)
    text = re.sub(rf"\bFY\s?'?({year})\b", lambda m: f"fiscal year {_full_year(m[1])}", text)
    text = re.sub(r"\bFY\b", "fiscal year", text)
    text = re.sub(r"\b(10|8|20|6)-([KQF])\b", r"\1 \2", text)
    text = re.sub(r"\bYoY\b", "year over year", text, flags=re.IGNORECASE)
    text = re.sub(r"\bQoQ\b", "quarter over quarter", text, flags=re.IGNORECASE)
    return _ISO_DATE.sub(lambda m: f"{calendar.month_name[int(m[2])]} {int(m[3])}, {m[1]}", text)


def _inline(text: str) -> str:
    """Word one run of prose, or one table cell, label or caption."""
    text = _MARKUP.sub(" ", text).replace("|", ", ")
    text = " ".join(text.split())
    text = _labels(text)
    # "was –5%": an en dash typed as a minus sign.
    text = re.sub(rf"(?<=[A-Za-z:=,] )–(?=(?:{_CUR})?\.?\d)", "−", text)
    text = _EXPRESSION.sub(_arithmetic, text)
    text = _PARENTHESES.sub(_parenthesised, text)
    # A true minus sign between figures is subtraction.
    text = re.sub(rf"(?<=[\d%]) − (?=(?:{_CUR})?\d)", " minus ", text)
    text = _RANGE.sub(_range, text)
    text = _AMOUNT.sub(_render, text)
    text = re.sub(r"(?<=\w)\s?/\s?share\b", " per share", text)
    for symbol, words in _SYMBOLS:
        text = text.replace(symbol, words)
    year_or_period = r"(?:first|second|third|fourth|fiscal|January|February|March|April|May"
    year_or_period += r"|June|July|August|September|October|November|December)\b"
    text = re.sub(rf"(?<=\d{{4}}) [-–—] (?={year_or_period})", " to ", text)
    text = re.sub(r"(?<=\d{4})\s?[–—]\s?(?=\d)", " to ", text)
    text = re.sub(r"\s*[–—]\s*", ", ", text).replace("·", ",")
    return text.replace("−", " negative ")


def spoken(text: str) -> str:
    """Render a validated answer for text-to-speech."""
    text = _BLOCK_MARKUP.sub("", _CITATIONS.sub("", text))
    tables: list[str] = []

    def hold(match: re.Match[str]) -> str:
        tables.append(_table(match))
        return f" {chr(0xE000 + len(tables) - 1)} "

    text = _TABLE.sub(hold, text)
    text = _LIST_ITEM.sub(lambda m: _sentence(m[1]), text)
    text = _inline(text)
    for index, table in enumerate(tables):
        text = text.replace(chr(0xE000 + index), table)
    text = " ".join(text.split())
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return re.sub(r",\s*(?=[,.;:!?])", "", text).strip(", ")
