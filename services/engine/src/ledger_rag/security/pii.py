"""Deterministic PII and sensitive-identifier redaction for text crossing a trust boundary.

The redactor is regex plus checksum, with no model call, so it is cheap enough for the
voice fast path. Every detector is tuned against financial prose: card numbers need a
brand prefix and a Luhn checksum, IBANs need a country length and mod-97, ABA routing and
unformatted SSNs need a nearby cue word, and every pattern refuses digits that belong to a
larger figure (dollar amounts, CIKs, accession numbers, CUSIP/ISIN, fiscal years).

Results carry only kinds and counts. Matched values are never stored, returned or logged
(AGENTS.md: no raw financial documents or prompts in logs).
"""

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

MAX_SCAN_CHARS = 1_000_000


class PiiMode(StrEnum):
    OFF = "off"
    REDACT = "redact"
    BLOCK = "block"


class PiiKind(StrEnum):
    SSN = "ssn"
    EIN = "ein"
    CREDIT_CARD = "credit_card"
    IBAN = "iban"
    ABA_ROUTING = "aba_routing"
    EMAIL = "email"
    PHONE = "phone"


# Earlier entries win when two detectors claim the same span.
_PRIORITY_ORDER: dict[PiiKind, int] = {
    kind: index
    for index, kind in enumerate(
        (
            PiiKind.CREDIT_CARD,
            PiiKind.IBAN,
            PiiKind.SSN,
            PiiKind.EIN,
            PiiKind.ABA_ROUTING,
            PiiKind.EMAIL,
            PiiKind.PHONE,
        )
    )
}


class PiiBlockedError(Exception):
    """Raised in ``block`` mode. Carries kinds and counts only, never the matched text."""

    def __init__(self, counts: Mapping[str, int]) -> None:
        self.counts: dict[str, int] = dict(counts)
        super().__init__(
            "Sensitive identifiers detected: "
            + ", ".join(f"{kind}={count}" for kind, count in sorted(self.counts.items()))
        )


@dataclass(frozen=True)
class PiiPolicy:
    mode: PiiMode = PiiMode.REDACT
    kinds: frozenset[PiiKind] = frozenset(PiiKind)
    # Corporate investor-relations addresses are routinely public in filings.
    allow_email_domains: frozenset[str] = frozenset()
    placeholder: str = "[REDACTED:{kind}]"

    def __post_init__(self) -> None:
        # Fail at construction: a bad template would otherwise surface on the first request.
        self.placeholder.format(kind="X")
        # Domains compare case-insensitively; store them lowercase whatever the caller passed.
        object.__setattr__(
            self, "allow_email_domains", frozenset(d.lower() for d in self.allow_email_domains)
        )


@dataclass(frozen=True)
class PiiResult:
    text: str
    counts: Mapping[str, int] = field(default_factory=dict)
    blocked: bool = False

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def changed(self) -> bool:
        return bool(self.counts) and not self.blocked


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    kind: PiiKind


# --- validators -------------------------------------------------------------------------


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def aba_checksum_valid(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    d = [int(char) for char in digits]
    if (d[0] * 10 + d[1]) not in _ABA_PREFIXES:
        return False
    return (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])) % 10 == 0


# Federal Reserve routing symbol ranges: 00-12 (thrift 21-32 offset), 61-72, 80.
_ABA_PREFIXES = frozenset([*range(0, 13), *range(21, 33), *range(61, 73), 80])

_EIN_PREFIXES = frozenset(
    [
        *range(1, 7),
        *range(10, 17),
        *range(20, 28),
        *range(30, 49),
        *range(50, 69),
        *range(71, 78),
        *range(80, 89),
        *range(90, 96),
        98,
        99,
    ]
)

_IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22,
    "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FO": 18, "FR": 27,
    "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20,
    "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24,
    "ME": 22, "MK": 19, "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24, "SC": 31,
    "SE": 24, "SI": 19, "SK": 24, "SM": 27, "TN": 24, "TR": 26, "UA": 29, "VA": 22,
    "VG": 24, "XK": 20,
}  # fmt: skip


def iban_valid(compact: str) -> bool:
    compact = compact.upper()
    if _IBAN_LENGTHS.get(compact[:2]) != len(compact):
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(char, 36)) for char in rearranged)
    return int(number) % 97 == 1


def _card_valid(digits: str) -> bool:
    length = len(digits)
    if not 13 <= length <= 19 or not luhn_valid(digits):
        return False
    if digits[0] == "4":
        return length in (13, 16, 19)
    two, four = int(digits[:2]), int(digits[:4])
    if 51 <= two <= 55 or 2221 <= four <= 2720:
        return length == 16
    if two in (34, 37):
        return length == 15
    if digits[:4] == "6011" or two == 65 or 644 <= int(digits[:3]) <= 649 or two == 62:
        return 16 <= length <= 19
    if 3528 <= four <= 3589:
        return 16 <= length <= 19
    if two in (36, 38, 39) or 300 <= int(digits[:3]) <= 305:
        return length in (14, 16)
    return False


# --- detectors --------------------------------------------------------------------------

# A candidate may not touch a larger numeric token: "$1,234", "12.5%", "0000320193-23-000106".
_NUM_BEFORE = r"(?<![\w$.,/\-+])"
_NUM_AFTER = r"(?![\w$%]|[.,]\d|-\d)"

_CARD_RE = re.compile(rf"{_NUM_BEFORE}\d(?:[ \-]?\d){{12,18}}{_NUM_AFTER}")
_SSN_RE = re.compile(rf"{_NUM_BEFORE}(\d{{3}})([- ])(\d{{2}})\2(\d{{4}}){_NUM_AFTER}")
_SSN_BARE_RE = re.compile(rf"{_NUM_BEFORE}\d{{9}}{_NUM_AFTER}")
_EIN_RE = re.compile(rf"{_NUM_BEFORE}(\d{{2}})-(\d{{7}}){_NUM_AFTER}")
_ABA_RE = _SSN_BARE_RE
_IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9\-])"
)
# National numbers need separators; a bare space-separated 3/3/4 digit group additionally needs
# a nearby phone cue (see ``_detect_phone``) because tables and figures look exactly like it.
_PHONE_RE = re.compile(
    r"(?<![\w$.,/\-+])(?:"
    r"(?:\+?1[ .\-]?)?(?:\(\d{3}\)[ .\-]?|\d{3}[ .\-])\d{3}[ .\-]\d{4}"
    r"|\+\d{1,3}[ .\-]?(?:\(\d{1,4}\)[ .\-]?)?\d{1,4}(?:[ .\-]\d{2,4}){2,4}"
    r")(?![\w$%]|[.,]\d|-\d)"
)

_SSN_CUE = re.compile(r"(?:\bssn\b|social\s+security|\bss\s*#|\bsocial\s+sec\b)", re.IGNORECASE)
_ABA_CUE = re.compile(r"(?:\baba\b|\brtn\b|routing|\btransit\s+number)", re.IGNORECASE)
_PHONE_CUE = re.compile(r"\b(?:tel(?:ephone)?|phone|call|fax|mobile|cell)\b", re.IGNORECASE)
_CUE_WINDOW = 40


def _has_cue(text: str, start: int, cue: re.Pattern[str]) -> bool:
    return cue.search(text, max(0, start - _CUE_WINDOW), start) is not None


def _detect_cards(text: str) -> list[_Span]:
    spans = []
    for match in _CARD_RE.finditer(text):
        raw = match.group()
        # Mixed separators or a lone space between short groups read as prose, not a card.
        separators = set(re.sub(r"\d", "", raw))
        if len(separators) > 1:
            continue
        if separators and not re.fullmatch(
            r"(?:\d{4}[ \-]){3}\d{1,7}|\d{4}[ \-]\d{6}[ \-]\d{5}", raw
        ):
            continue
        if _card_valid(re.sub(r"\D", "", raw)):
            spans.append(_Span(match.start(), match.end(), PiiKind.CREDIT_CARD))
    return spans


def _detect_ssn(text: str) -> list[_Span]:
    spans = []
    for match in _SSN_RE.finditer(text):
        area, group, serial = match.group(1), match.group(3), match.group(4)
        if area in ("000", "666") or area[0] == "9" or group == "00" or serial == "0000":
            continue
        spans.append(_Span(match.start(), match.end(), PiiKind.SSN))
    for match in _SSN_BARE_RE.finditer(text):
        digits = match.group()
        if (
            _has_cue(text, match.start(), _SSN_CUE)
            and digits[:3] not in ("000", "666")
            and digits[0] != "9"
            and digits[3:5] != "00"
            and digits[5:] != "0000"
        ):
            spans.append(_Span(match.start(), match.end(), PiiKind.SSN))
    return spans


def _detect_ein(text: str) -> list[_Span]:
    return [
        _Span(match.start(), match.end(), PiiKind.EIN)
        for match in _EIN_RE.finditer(text)
        if int(match.group(1)) in _EIN_PREFIXES
    ]


def _detect_aba(text: str) -> list[_Span]:
    return [
        _Span(match.start(), match.end(), PiiKind.ABA_ROUTING)
        for match in _ABA_RE.finditer(text)
        if _has_cue(text, match.start(), _ABA_CUE) and aba_checksum_valid(match.group())
    ]


def _detect_iban(text: str) -> list[_Span]:
    return [
        _Span(match.start(), match.end(), PiiKind.IBAN)
        for match in _IBAN_RE.finditer(text)
        if iban_valid(match.group().replace(" ", ""))
    ]


def _detect_phone(text: str) -> list[_Span]:
    spans = []
    for match in _PHONE_RE.finditer(text):
        raw = match.group()
        # Parentheses, an international plus, dashes or dots read as a phone number; digits
        # separated only by spaces ("394 328 3654") do so only next to a cue word.
        formatted = any(char in raw for char in "()+-.")
        if formatted or _has_cue(text, match.start(), _PHONE_CUE):
            spans.append(_Span(match.start(), match.end(), PiiKind.PHONE))
    return spans


class PiiRedactor:
    """Scan and optionally rewrite text according to a ``PiiPolicy``."""

    def __init__(self, policy: PiiPolicy | None = None) -> None:
        self.policy = policy or PiiPolicy()

    def _email_spans(self, text: str) -> list[_Span]:
        allowed = self.policy.allow_email_domains
        return [
            _Span(match.start(), match.end(), PiiKind.EMAIL)
            for match in _EMAIL_RE.finditer(text)
            if match.group().rsplit("@", 1)[1].lower() not in allowed
        ]

    def _spans(self, text: str) -> list[_Span]:
        kinds = self.policy.kinds
        found: list[_Span] = []
        if PiiKind.CREDIT_CARD in kinds:
            found += _detect_cards(text)
        if PiiKind.IBAN in kinds:
            found += _detect_iban(text)
        if PiiKind.SSN in kinds:
            found += _detect_ssn(text)
        if PiiKind.EIN in kinds:
            found += _detect_ein(text)
        if PiiKind.ABA_ROUTING in kinds:
            found += _detect_aba(text)
        if PiiKind.EMAIL in kinds:
            found += self._email_spans(text)
        if PiiKind.PHONE in kinds:
            found += _detect_phone(text)
        found.sort(key=lambda s: (s.start, -(s.end - s.start), _PRIORITY_ORDER[s.kind]))
        chosen: list[_Span] = []
        cursor = 0
        for span in found:
            if span.start >= cursor:
                chosen.append(span)
                cursor = span.end
        return chosen

    def count(self, text: str) -> Mapping[str, int]:
        """Detected kinds and counts without rewriting; honours ``kinds`` but not ``mode``."""
        if len(text) > MAX_SCAN_CHARS:
            raise ValueError("Text exceeds the redaction scan limit")
        return dict(Counter(span.kind.value for span in self._spans(text)))

    def process(self, text: str) -> PiiResult:
        """Apply the policy. ``block`` returns ``blocked=True`` with the original text withheld."""
        if self.policy.mode is PiiMode.OFF or not text:
            return PiiResult(text)
        if len(text) > MAX_SCAN_CHARS:
            raise ValueError("Text exceeds the redaction scan limit")
        spans = self._spans(text)
        if not spans:
            return PiiResult(text)
        counts = dict(Counter(span.kind.value for span in spans))
        if self.policy.mode is PiiMode.BLOCK:
            return PiiResult("", counts, blocked=True)
        parts: list[str] = []
        cursor = 0
        for span in spans:
            parts.append(text[cursor : span.start])
            parts.append(self.policy.placeholder.format(kind=span.kind.value.upper()))
            cursor = span.end
        parts.append(text[cursor:])
        return PiiResult("".join(parts), counts)

    def enforce(self, text: str) -> PiiResult:
        """Like ``process`` but raises ``PiiBlockedError`` in ``block`` mode."""
        result = self.process(text)
        if result.blocked:
            raise PiiBlockedError(result.counts)
        return result
