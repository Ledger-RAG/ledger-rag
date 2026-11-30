"""Deterministic table- and period-aware reordering of already authorized candidates.

Financial questions are usually answered by one table cell whose meaning depends on
the fiscal period, the reporting scale (millions, thousands, bps) and the row and
column labels. Dense and cross-encoder scores are blind to most of that, so a 2021
table can outrank the 2023 one. This stage adds a bounded, explainable adjustment from
structural signals only; it runs in microseconds on CPU, calls no model and no network.

Invariants:

- The stage only reorders and truncates candidates the inner retriever returned. It never
  adds, removes or rewrites a chunk, so tenant, group ACL and publication-date filters
  (applied by the retriever before ranking) are untouched. :class:`TableBoostRetriever`
  re-checks authorization and fails closed, like the cross-encoder stage.
- ``as_of`` is a publication date. Fiscal periods are read from the question and chunk
  text only; ``as_of`` never feeds the period signal.
- Original ``Hit.score`` values are preserved and never rewritten. Only the order changes.
  Explanations carry the adjustment. Truncating to ``top_k`` after reordering can still
  shift the top score that downstream abstention reads (the maximum over the returned
  hits): a boosted lower-scored hit can push the inner retriever's best-scoring hit out
  of the window, so the returned maximum is at most, and may be below, the inner top
  score. Calibrate ``abstain_min_top_score`` with the stage enabled.
- Voice bypasses the stage by default to keep the bounded fast path unchanged.
- Chunk text is untrusted data: it is only tokenized and matched, never interpreted.

Adjustments are heuristics. They are a proposal until an ablation (see
``ledger_rag.evaluation.benchmarks.suite``) measures them on a development split.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ledger_rag.core.contracts import Retriever
from ledger_rag.core.models import Chunk, Hit, Principal, Profile, QueryRequest
from ledger_rag.retrieval.memory import authorized

SCALE_MULTIPLIER: Mapping[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_SCALE_WORDS = (
    (re.compile(r"\b(?:thousands?|\$?\s?000s|in k)\b|\(\$000s?\)|\b000s\b", re.I), "thousand"),
    (re.compile(r"\b(?:millions?|mm|mn)\b|\$\s?m\b", re.I), "million"),
    (re.compile(r"\b(?:billions?|bn)\b|\$\s?b\b", re.I), "billion"),
    (re.compile(r"\btrillions?\b", re.I), "trillion"),
)
_BPS = re.compile(r"\b(?:bps|basis points?)\b", re.I)
_PERCENT = re.compile(r"%|\bpercent(?:age)?\b|\bper ?cent\b", re.I)
_YEAR = re.compile(r"(?<![\d.,$])((?:19|20)\d{2})(?!\d|,\d|\.\d)")
_FY_SHORT = re.compile(r"\bFY\s?'?(\d{2})\b", re.I)
_QUARTER = re.compile(r"\bQ([1-4])\b|\b([1-4])Q\b", re.I)
_QUARTER_WORD = re.compile(r"\b(first|second|third|fourth)[ -]quarter\b", re.I)
_QUARTERLY = re.compile(
    r"\bquarter(?:ly|s)?\b|\bQ[1-4]\b|\b[1-4]Q\b|\b(?:three|six|nine) months\b|\b10-Q\b", re.I
)
_QUARTER_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_WORD = re.compile(r"[A-Za-z][A-Za-z&'-]*|\d+(?:\.\d+)?")
_TICKER = re.compile(r"\b[A-Z]{2,5}\b")
_NUMERIC_QUESTION = re.compile(
    r"\b(?:how much|how many|what (?:is|was|were)|total|percent|percentage|ratio|margin|"
    r"change|increase|decrease|growth|average|difference|rate|revenue|income|expense|cost)\b",
    re.I,
)
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were what which who whom with did do does how much many than then there their these "
    "those over under between during per into out up down about after before company year "
    "years fiscal ended end total number amount value report reported reports according "
    "change changed percent percentage million millions billion billions thousand thousands "
    "bps basis points quarter".split()
)
# Capitalized tokens that are not company names or tickers.
_NON_ENTITIES = frozenset(
    "FY Q1 Q2 Q3 Q4 GAAP EPS USD YOY QOQ CEO CFO SEC US USA IFRS EBIT EBITDA ROE ROA ROI "
    "ROIC CAGR NET FCF PE OPEX CAPEX COGS SGA MD INC LLC LTD CORP PLC THE AND FOR WHAT HOW "
    "WHEN WHICH DID DOES ITEM NOTE TABLE".split()
)
_SEPARATOR = re.compile(r"\s*\|[\s:|-]+\|\s*")


@dataclass(frozen=True)
class BoostConfig:
    """Weights of each signal; the summed adjustment is clamped to [-max_penalty, max_boost]."""

    period: float = 0.30
    quarter: float = 0.25
    scale: float = 0.20
    row_label: float = 0.25
    column_label: float = 0.10
    entity: float = 0.20
    table: float = 0.05
    max_boost: float = 1.00
    max_penalty: float = 0.50
    # Scores are scaled by at least this share of the best score, so a tight score
    # range (cosine 0.81-0.83) is not stretched to [0, 1] and drowned out noise.
    min_span_ratio: float = 0.2

    def __post_init__(self) -> None:
        weights = (
            self.period,
            self.quarter,
            self.scale,
            self.row_label,
            self.column_label,
            self.entity,
            self.table,
        )
        if any(weight < 0 for weight in weights) or self.max_boost < 0 or self.max_penalty < 0:
            raise ValueError("Boost weights and bounds must be non-negative")
        if self.min_span_ratio < 0:
            raise ValueError("min_span_ratio must be non-negative")


@dataclass(frozen=True)
class QueryAnchors:
    """What the question pins down: periods, scale, entities and the terms it asks about."""

    years: frozenset[int]
    quarters: frozenset[int]
    quarterly: bool
    scales: frozenset[str]
    entities: frozenset[str]
    terms: frozenset[str]
    numeric: bool


@dataclass(frozen=True)
class TableProfile:
    """Structure of a chunk read from its own text; empty when the chunk is plain prose."""

    is_table: bool
    column_headers: tuple[str, ...]
    row_labels: tuple[str, ...]
    years: frozenset[int]
    header_years: frozenset[int]
    quarters: frozenset[int]
    scales: frozenset[str]
    entity_tokens: frozenset[str]
    has_entity_metadata: bool


@dataclass(frozen=True)
class BoostBreakdown:
    """Per-signal contributions (already weighted) and the clamped total."""

    components: Mapping[str, float]
    total: float


@dataclass(frozen=True)
class RankedHit:
    hit: Hit
    base_rank: int
    normalized_base: float
    boost: BoostBreakdown
    final: float


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _terms(text: str) -> frozenset[str]:
    out: set[str] = set()
    for raw in _WORD.findall(text):
        word = raw.lower().strip("'-&")
        if (
            len(word) < 2
            or word in _STOPWORDS
            or word.isdigit()
            or re.fullmatch(r"\d+(?:\.\d+)?", word)
        ):
            continue
        out.add(_stem(word))
    return frozenset(out)


def _expand_two_digit_year(value: int) -> int:
    """Pivot like four-digit years (docs/ARCHITECTURE.md): 50-99 -> 19xx, 00-49 -> 20xx."""
    return 1900 + value if value >= 50 else 2000 + value


def _years(text: str) -> frozenset[int]:
    found = {int(match) for match in _YEAR.findall(text)}
    found.update(_expand_two_digit_year(int(match)) for match in _FY_SHORT.findall(text))
    return frozenset(found)


def _quarters(text: str) -> frozenset[int]:
    found = {int(a or b) for a, b in _QUARTER.findall(text)}
    found.update(_QUARTER_ORDINAL[word.lower()] for word in _QUARTER_WORD.findall(text))
    return frozenset(found)


def _scales(text: str) -> frozenset[str]:
    found = {name for pattern, name in _SCALE_WORDS if pattern.search(text)}
    if _BPS.search(text):
        found.add("bps")
    return frozenset(found)


def _entities(question: str) -> frozenset[str]:
    out = {match.lower() for match in _TICKER.findall(question) if match not in _NON_ENTITIES}
    # Capitalized words after the first are names ("Apple", "Procter & Gamble").
    words = question.split()
    for position, raw in enumerate(words):
        word = raw.strip("?,.;:()\"'")
        if position == 0 or len(word) < 3 or not word[0].isupper():
            continue
        if word.isupper() and word not in _NON_ENTITIES:
            continue
        if word.upper() in _NON_ENTITIES or word.lower() in _STOPWORDS:
            continue
        stripped = word.removesuffix("'s").removesuffix("’s")
        if stripped.isalpha():
            out.add(stripped.lower())
    return frozenset(out)


def parse_question(question: str) -> QueryAnchors:
    """Extract anchors from the question; every extractor is a bounded regex."""
    text = question[:4000]
    return QueryAnchors(
        years=_years(text),
        quarters=_quarters(text),
        quarterly=bool(_QUARTERLY.search(text)),
        scales=_scales(text),
        entities=_entities(text),
        terms=_terms(_YEAR.sub(" ", text)),
        numeric=bool(_NUMERIC_QUESTION.search(text)),
    )


def _cells(line: str) -> list[str]:
    body = line.strip().removeprefix("|")
    if body.endswith("|"):
        body = body[:-1]
    return [cell.strip() for cell in body.split("|")]


def _table_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.lstrip().startswith("|")]


def profile_chunk(chunk: Chunk) -> TableProfile:
    """Read table structure from the chunk's Markdown text or v2 linearized index text."""
    lines = _table_lines(chunk.text)
    headers: list[str] = []
    labels: list[str] = []
    corner = ""
    if len(lines) >= 2:
        rows = [line for line in lines if not _SEPARATOR.fullmatch(line)]
        columns = _cells(rows[0]) if rows else []
        corner = columns[0] if columns else ""
        headers = [cell for cell in columns[1:] if cell]
        labels = [cells[0] for cells in map(_cells, rows[1:]) if cells and cells[0]]
    is_table = bool(headers or labels)
    # v2 index text linearizes rows as "label | column header: value" and adds
    # "Units:" and "Column:" lines; read them when the Markdown is absent.
    indexed = chunk.index_text or ""
    for line in indexed.splitlines():
        if line.startswith("Units:") or line.startswith("Rows:"):
            corner = corner or line.split(":", 1)[1]
        elif line.startswith("Column:"):
            headers.append(line.split(":", 1)[1].strip())
        elif line.count("|") == 1 and ": " in line.split("|", 1)[1]:
            label, rest = (part.strip() for part in line.split("|", 1))
            labels.append(label)
            headers.append(rest.split(": ", 1)[0].strip())
            is_table = True
    header_text = " ".join([corner, *headers])
    metadata_text = " ".join(
        chunk.metadata.get(key, "") for key in ("company", "ticker", "fiscal_year")
    )
    entity_text = " ".join([chunk.title, metadata_text, chunk.text[:300], indexed[:300]])
    full = " ".join([chunk.title, chunk.text, indexed, metadata_text])
    return TableProfile(
        is_table=is_table,
        column_headers=tuple(dict.fromkeys(headers)),
        row_labels=tuple(dict.fromkeys(labels)),
        years=_years(full),
        header_years=_years(header_text),
        quarters=_quarters(f"{header_text} {chunk.title}"),
        scales=_scales(f"{header_text} {chunk.title} {chunk.text[:300]}"),
        entity_tokens=_terms(entity_text)
        | frozenset(word.lower() for word in _WORD.findall(entity_text)),
        has_entity_metadata=bool(chunk.metadata.get("company") or chunk.metadata.get("ticker")),
    )


def _overlap(anchor: frozenset[int], found: frozenset[int]) -> float:
    """Share of anchored values present in the chunk; negative when it names others only."""
    if not anchor or not found:
        return 0.0
    hit = len(anchor & found) / len(anchor)
    return hit if hit else -0.5


def _row_signal(terms: frozenset[str], labels: Sequence[str]) -> float:
    if not terms or not labels:
        return 0.0
    best = 0.0
    for label in labels:
        tokens = _terms(label)
        if not tokens:
            continue
        shared = len(terms & tokens)
        # Coverage of the row label dominates; the question share breaks ties.
        best = max(best, (shared / len(tokens)) * 0.8 + min(1.0, shared / len(terms)) * 0.2)
    return best


def _column_signal(terms: frozenset[str], headers: Sequence[str]) -> float:
    if not terms or not headers:
        return 0.0
    tokens: set[str] = set()
    for header in headers:
        tokens |= _terms(_YEAR.sub(" ", header))
    return min(1.0, len(terms & tokens) / 2) if tokens else 0.0


def _scale_signal(anchor: frozenset[str], found: frozenset[str]) -> float:
    if not anchor or not found:
        return 0.0
    return 1.0 if anchor & found else -0.5


def _entity_signal(anchor: frozenset[str], profile: TableProfile) -> float:
    if not anchor:
        return 0.0
    if anchor & profile.entity_tokens:
        return 1.0
    return -0.5 if profile.has_entity_metadata else 0.0


def score_chunk(anchors: QueryAnchors, chunk: Chunk, config: BoostConfig) -> BoostBreakdown:
    """Weighted signals for one chunk; independent of every other candidate."""
    profile = profile_chunk(chunk)
    # Header years name the column periods; prefer them, else any year in the chunk.
    period_pool = profile.header_years or profile.years
    # A quarterly table answers an annual question poorly; the reverse is left alone.
    quarter_signal = (
        _overlap(anchors.quarters, profile.quarters)
        if anchors.quarters
        else (-0.5 if profile.quarters and not anchors.quarterly else 0.0)
    )
    components = {
        "period": config.period * _overlap(anchors.years, period_pool),
        "quarter": config.quarter * quarter_signal,
        "scale": config.scale * _scale_signal(anchors.scales, profile.scales),
        "row_label": config.row_label * _row_signal(anchors.terms, profile.row_labels),
        "column_label": config.column_label * _column_signal(anchors.terms, profile.column_headers),
        "entity": config.entity * _entity_signal(anchors.entities, profile),
        "table": config.table if profile.is_table and anchors.numeric else 0.0,
    }
    total = max(-config.max_penalty, min(config.max_boost, sum(components.values())))
    return BoostBreakdown(
        components={name: round(value, 6) for name, value in components.items()},
        total=round(total, 6),
    )


@dataclass(frozen=True)
class TableBoost:
    """Composable stage: rank candidates by normalized base score plus the adjustment."""

    config: BoostConfig = field(default_factory=BoostConfig)

    def rank(self, question: str, hits: Sequence[Hit]) -> list[RankedHit]:
        if not hits:
            return []
        anchors = parse_question(question)
        scores = [hit.score for hit in hits]
        low, high = min(scores), max(scores)
        span = high - low
        if span > 0:
            span = max(span, self.config.min_span_ratio * max(abs(high), abs(low)))
        ranked = []
        for position, hit in enumerate(hits):
            normalized = (hit.score - low) / span if span > 0 else 1.0
            boost = score_chunk(anchors, hit.chunk, self.config)
            ranked.append(
                RankedHit(hit, position, normalized, boost, round(normalized + boost.total, 9))
            )
        ranked.sort(key=lambda item: (-item.final, item.base_rank))
        return ranked

    def rerank(self, question: str, hits: Sequence[Hit], top_k: int | None = None) -> list[Hit]:
        """Reordered hits with their original scores; a permutation (or prefix) of the input."""
        ordered = [item.hit for item in self.rank(question, hits)]
        return ordered if top_k is None else ordered[:top_k]


class TableBoostRetriever:
    """Retriever decorator: widen, check authorization again, reorder and truncate."""

    def __init__(
        self,
        inner: Retriever,
        *,
        candidates: int = 20,
        boost: TableBoost | None = None,
        apply_to_voice: bool = False,
    ) -> None:
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self.inner = inner
        self.candidates = candidates
        self.boost = boost or TableBoost()
        self.apply_to_voice = apply_to_voice

    async def search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
        if query.profile == Profile.VOICE and not self.apply_to_voice:
            return await self.inner.search(query, principal)
        # The widened query keeps tenant, groups and as_of; only the depth changes.
        pool = await self.inner.search(
            query.model_copy(update={"top_k": max(self.candidates, query.top_k)}), principal
        )
        if any(not authorized(hit.chunk, principal, query) for hit in pool):
            raise RuntimeError("Unauthorized table-boost candidates")
        return self.boost.rerank(query.question, pool, query.top_k)

    async def upsert(self, chunks: list[Chunk]) -> None:
        await self.inner.upsert(chunks)

    async def update_document_acl(
        self, tenant_id: str, document_id: str, allowed_groups: list[str]
    ) -> int:
        return await self.inner.update_document_acl(tenant_id, document_id, allowed_groups)

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        return await self.inner.delete_document(tenant_id, document_id)

    async def ready(self) -> bool:
        return await self.inner.ready()

    def collectors(self) -> list[Any]:
        collectors = getattr(self.inner, "collectors", None)
        return list(collectors()) if collectors is not None else []

    async def bootstrap(self) -> None:
        bootstrap = getattr(self.inner, "bootstrap", None)
        if bootstrap is not None:
            await bootstrap()

    async def close(self) -> None:
        await self.inner.close()
