"""Trust-boundary helpers shared by the REST API, MCP adapter, voice gateway and service.

Builds the PII redactor and audit logger from ``Settings`` and shapes what crosses each
boundary: question and history text on the way in, documents at ingestion, answers on the
way out. Audit entries carry kinds, counts, fixed codes and normalized identifiers only;
matched values, prompts and answers never reach the log (AGENTS.md).
"""

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from fastapi import HTTPException
from pydantic import ValidationError

from ledger_rag.core.config import Settings
from ledger_rag.core.models import (
    MAX_QUOTE_CHARS,
    MAX_SOURCE_CHARS,
    MAX_TITLE_CHARS,
    Answer,
    Calculation,
    Citation,
    Document,
    Evidence,
    Principal,
    QueryRequest,
)
from ledger_rag.observability.audit import (
    MAX_DOC_IDS,
    AuditEventType,
    AuditLogger,
    JsonlFileAuditSink,
    is_audit_token,
    pseudonymize_identifier,
)
from ledger_rag.security.auth import Authenticator
from ledger_rag.security.pii import PiiKind, PiiMode, PiiPolicy, PiiRedactor, PiiResult

Boundary = Literal["query", "ingest", "response"]
Channel = Literal["rest", "stream", "mcp", "voice", "cli"]
_REQUEST_ID = re.compile(r"^[0-9a-fA-F][0-9a-fA-F\-]{7,63}$")
BLOCKED_DETAIL = "Request blocked by PII policy"
OVERSIZED_DETAIL = "Redacted request exceeds size limits"


def make_redactor(settings: Settings) -> PiiRedactor:
    """Policy from settings; mode ``off`` makes ``process`` a no-op."""
    kinds = frozenset(PiiKind(kind) for kind in settings.pii_kinds) or frozenset(PiiKind)
    return PiiRedactor(
        PiiPolicy(
            mode=PiiMode(settings.pii_mode),
            kinds=kinds,
            allow_email_domains=frozenset(settings.pii_allow_email_domains),
        )
    )


def make_audit_logger(settings: Settings) -> AuditLogger | None:
    """File-backed hash chain when ``audit_log_path`` is set; otherwise auditing is off."""
    if settings.audit_log_path is None:
        return None
    key = settings.audit_hmac_key.get_secret_value().encode() if settings.audit_hmac_key else None
    return AuditLogger(
        JsonlFileAuditSink(settings.audit_log_path, fsync=settings.audit_fsync), hmac_key=key
    )


def audit_doc_ids(ids: Iterable[str]) -> list[str]:
    """Deduplicate, replace non-identifier ids with a hash, and cap at ``MAX_DOC_IDS``.

    An id with whitespace, over 256 characters, a credential prefix or PII-shaped content
    would make the audit record reject the whole event, so it is recorded as ``sha256-<hex>``.
    """
    normalized: dict[str, None] = {}
    for raw in ids:
        value = pseudonymize_identifier(raw)
        if is_audit_token(value):
            normalized.setdefault(value)
        if len(normalized) >= MAX_DOC_IDS:
            break
    return list(normalized)


def audit_request_id(request_id: str | None) -> str | None:
    """Audit request ids are hex-and-dash; anything else (for example a voice turn) is dropped."""
    return request_id if request_id and _REQUEST_ID.match(request_id) else None


def auth_failure_code(error: HTTPException, *, had_credentials: bool = True) -> str | None:
    """Closed outcome code for an authentication rejection, or None for non-auth errors."""
    if error.status_code == 401:
        return "invalid_credentials" if had_credentials else "missing_credentials"
    if error.status_code == 403:
        return "missing_scope" if "scope" in str(error.detail).lower() else "missing_role"
    return None


FailureKey = tuple[str, str, str]  # (event type, outcome, scope digest)


@dataclass
class _Window:
    started: float
    written: int = 0
    suppressed: int = 0


class FailureAuditGate:
    """Bounds durable audit writes caused by rejected traffic (401/403/429).

    Rejections arrive before or without quota, so recording each one would make the audit
    disk an unbounded sink. Per (event, outcome, scope) key at most ``per_window`` records
    are written per window; the rest are counted. A count is cleared only after a record
    carrying it is written: it rides on the key's next record, or on a ``summary`` record
    once its window has ended (written on the next rejection anywhere), on LRU eviction,
    and at shutdown (``drain``). Process-local, like the rate limiter; a crash loses only
    the counts of the current window.
    """

    def __init__(
        self, *, per_window: int = 10, window_seconds: float = 60.0, max_keys: int = 4096
    ) -> None:
        if per_window < 1 or window_seconds <= 0 or max_keys < 1:
            raise ValueError("Invalid failure-audit bounds")
        self.per_window = per_window
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._keys: OrderedDict[FailureKey, _Window] = OrderedDict()
        self._orphans: dict[FailureKey, int] = {}
        self._lock = threading.Lock()

    def admit(self, key: FailureKey) -> int | None:
        """Pending suppressed count to report with this record, or None to skip writing."""
        now = time.monotonic()
        with self._lock:
            window = self._keys.pop(key, None) or _Window(now)
            if now - window.started >= self.window_seconds:
                window.started, window.written = now, 0
            self._keys[key] = window
            while len(self._keys) > self.max_keys:
                evicted, old = self._keys.popitem(last=False)
                if old.suppressed:
                    self._orphans[evicted] = self._orphans.get(evicted, 0) + old.suppressed
            if window.written >= self.per_window:
                window.suppressed += 1
                return None
            window.written += 1
            return window.suppressed

    def reported(self, key: FailureKey, count: int) -> None:
        """A record carrying ``count`` suppressed rejections was written."""
        with self._lock:
            window = self._keys.get(key)
            if window is not None:
                window.suppressed = max(0, window.suppressed - count)

    def due(self, *, everything: bool = False) -> list[tuple[FailureKey, int]]:
        """Take counts that need a summary record: evicted keys and ended windows (all
        pending counts with ``everything``). Call ``restore`` if writing them fails."""
        now = time.monotonic()
        with self._lock:
            taken = list(self._orphans.items())
            self._orphans.clear()
            for key, window in self._keys.items():
                ended = now - window.started >= self.window_seconds
                if window.suppressed and (everything or ended):
                    taken.append((key, window.suppressed))
                    window.suppressed = 0
            return taken

    def restore(self, taken: Iterable[tuple[FailureKey, int]]) -> None:
        with self._lock:
            for key, count in taken:
                self._orphans[key] = self._orphans.get(key, 0) + count


def _failure_scope(principal: Principal | None) -> str:
    if principal is None:
        return "anonymous"
    return hashlib.sha256(f"{principal.tenant_id}/{principal.subject}".encode()).hexdigest()


async def flush_failures(
    audit: AuditLogger | None, gate: FailureAuditGate | None, *, everything: bool = False
) -> None:
    """Write ``summary`` records for suppressed rejections; counts survive a failed write."""
    if audit is None or gate is None:
        return
    taken = gate.due(everything=everything)
    for index, ((event, outcome, _), count) in enumerate(taken):
        try:
            await audit.arecord(
                AuditEventType(event),
                outcome=outcome,
                decisions={"suppressed": count, "summary": "window"},
            )
        except BaseException:
            gate.restore(taken[index:])
            raise


async def record_failure(
    audit: AuditLogger | None,
    gate: FailureAuditGate | None,
    event_type: AuditEventType,
    *,
    outcome: str,
    principal: Principal | None = None,
    request_id: str | None,
    decisions: Mapping[str, str | int] | None = None,
) -> None:
    """Write a rejection record through ``gate`` (unbounded when ``gate`` is None)."""
    if audit is None:
        return
    pending = 0
    key: FailureKey = (event_type.value, outcome, _failure_scope(principal))
    if gate is not None:
        await flush_failures(audit, gate)
        admitted = gate.admit(key)
        if admitted is None:
            return
        pending = admitted
    merged: dict[str, str | int] = dict(decisions or {})
    if pending:
        merged["suppressed"] = pending
    await audit.arecord(
        event_type,
        principal=principal,
        request_id=audit_request_id(request_id),
        outcome=outcome,
        decisions=merged,
    )
    if gate is not None and pending:
        gate.reported(key, pending)


async def authenticate_audited(
    auth: Authenticator,
    audit: AuditLogger | None,
    authorization: str | None,
    *,
    request_id: str | None,
    gate: FailureAuditGate | None = None,
) -> Principal:
    """Authenticate; record a rejection as ``AUTH_FAILURE`` without the credential."""
    try:
        return await auth.authenticate(authorization)
    except HTTPException as error:
        code = auth_failure_code(error, had_credentials=bool(authorization))
        if code is not None:
            await record_failure(
                audit, gate, AuditEventType.AUTH_FAILURE, outcome=code, request_id=request_id
            )
        raise


def screen_document(
    pii: PiiRedactor, document: Document
) -> tuple[Document | None, dict[str, int], bool]:
    """Redact title, text and source before chunking and embedding.

    Returns ``(document, counts, blocked)``. The document is None when the policy blocks it
    or when placeholders outgrow a field bound: it is never silently truncated.
    """
    results = [pii.process(value) for value in (document.title, document.text, document.source)]
    counts: dict[str, int] = {}
    for result in results:
        for kind, count in result.counts.items():
            counts[kind] = counts.get(kind, 0) + count
    if any(result.blocked for result in results):
        return None, counts, True
    if not any(result.total for result in results):
        return document, counts, False
    title, text, source = (result.text for result in results)
    try:
        return (
            Document.model_validate(
                {**document.model_dump(), "title": title, "text": text, "source": source}
            ),
            counts,
            False,
        )
    except ValidationError:
        return None, counts, False


async def record_pii(
    audit: AuditLogger | None,
    pii: PiiRedactor,
    principal: Principal | None,
    counts: Mapping[str, int],
    *,
    blocked: bool,
    boundary: Boundary,
    request_id: str | None,
    doc_ids: Iterable[str] = (),
) -> None:
    if audit is None:
        return
    await audit.arecord(
        AuditEventType.PII_REDACTION,
        principal=principal,
        request_id=audit_request_id(request_id),
        doc_ids=audit_doc_ids(doc_ids),
        outcome="blocked" if blocked else "redacted",
        pii_counts=counts,
        decisions={"pii_mode": pii.policy.mode.value, "boundary": boundary},
    )


@dataclass(frozen=True)
class ScreenedQuery:
    query: QueryRequest
    blocked: bool = False


async def screen_query(
    pii: PiiRedactor,
    audit: AuditLogger | None,
    query: QueryRequest,
    principal: Principal,
    *,
    request_id: str | None,
) -> ScreenedQuery:
    """Redact the question and history. In ``block`` mode nothing is rewritten and
    ``blocked`` is set; the caller maps that to its protocol's refusal."""
    if pii.policy.mode is PiiMode.OFF:
        return ScreenedQuery(query)
    totals: dict[str, int] = {}
    blocked = False
    question = pii.process(query.question)
    history = [pii.process(message.content) for message in query.history]
    for result in (question, *history):
        blocked = blocked or result.blocked
        for kind, count in result.counts.items():
            totals[kind] = totals.get(kind, 0) + count
    if not totals:
        return ScreenedQuery(query)
    redacted: QueryRequest | None = None
    if not blocked:
        try:
            # Placeholders are longer than short spans such as emails, so redaction can push
            # a valid request past its size contract; validate again instead of copying.
            redacted = QueryRequest.model_validate(
                {
                    **query.model_dump(),
                    "question": question.text,
                    "history": [
                        {"role": message.role, "content": result.text}
                        for message, result in zip(query.history, history, strict=True)
                    ],
                }
            )
        except ValidationError:
            redacted = None
    await record_pii(
        audit,
        pii,
        principal,
        totals,
        blocked=blocked or redacted is None,
        boundary="query",
        request_id=request_id,
    )
    if blocked:
        return ScreenedQuery(query, blocked=True)
    if redacted is None:
        raise HTTPException(422, OVERSIZED_DETAIL)
    return ScreenedQuery(redacted)


@dataclass
class OutboundScreen:
    """Accumulates PII findings across every text field of one outbound payload."""

    pii: PiiRedactor
    counts: dict[str, int] = field(default_factory=dict)
    blocked: bool = False

    def scan(self, text: str) -> PiiResult:
        result = self.pii.process(text)
        self.blocked = self.blocked or result.blocked
        for kind, count in result.counts.items():
            self.counts[kind] = self.counts.get(kind, 0) + count
        return result

    def citation(self, citation: Citation) -> Citation | None:
        """Redacted copy, the original when clean, or None when it must be withheld."""
        title, quote = self.scan(citation.title), self.scan(citation.quote)
        source = self.scan(citation.source)
        if not title.total and not quote.total and not source.total:
            return citation
        if title.blocked or quote.blocked or source.blocked:
            return None
        if (
            len(title.text) > MAX_TITLE_CHARS
            or len(quote.text) > MAX_QUOTE_CHARS
            or len(source.text) > MAX_SOURCE_CHARS
            # External citations must keep the source URL their provenance names.
            or (source.total and citation.provenance is not None)
        ):
            # A rewrite would break a bound or provenance; never truncate evidence to fit.
            self.blocked = True
            return None
        return citation.model_copy(
            update={"title": title.text, "quote": quote.text, "source": source.text}
        )

    def calculation(self, calculation: Calculation) -> bool:
        """True when an operand quote carries PII; calculations are withheld, never edited,
        because rewriting a bound operand would break its numeric provenance."""
        found = False
        for step in calculation.steps:
            for operand in step.operands:
                for text in (operand.quote, operand.source_value):
                    if text and self.scan(text).total:
                        found = True
        return found


def screens_responses(pii: PiiRedactor | None, settings: Settings) -> bool:
    return pii is not None and settings.pii_scan_responses and pii.policy.mode is not PiiMode.OFF


async def screen_citations(
    pii: PiiRedactor,
    audit: AuditLogger | None,
    citations: list[Citation],
    principal: Principal | None,
    *,
    request_id: str | None,
) -> list[Citation]:
    """Outbound evidence (SSE ``evidence`` event, MCP search): redact titles and quotes;
    in ``block`` mode drop flagged citations before they are released."""
    screen = OutboundScreen(pii)
    kept = [c for c in (screen.citation(citation) for citation in citations) if c is not None]
    if screen.counts:
        await record_pii(
            audit,
            pii,
            principal,
            screen.counts,
            blocked=len(kept) < len(citations),
            boundary="response",
            request_id=request_id,
            doc_ids=[c.document_id for c in citations],
        )
    return kept


async def screen_evidence(
    pii: PiiRedactor,
    audit: AuditLogger | None,
    evidence: Evidence,
    principal: Principal | None,
    *,
    request_id: str | None,
) -> Evidence:
    """``screen_citations`` for the streaming evidence event, sources included; every
    finding is counted in one ``PII_REDACTION`` record."""
    screen = OutboundScreen(pii)
    citations = [
        c for c in (screen.citation(citation) for citation in evidence.citations) if c is not None
    ]
    sources: list[str] = []
    for source in evidence.sources:
        result = screen.scan(source)
        if not result.total:
            sources.append(source)
        elif not result.blocked and len(result.text) <= MAX_SOURCE_CHARS:
            sources.append(result.text)
    if screen.counts:
        await record_pii(
            audit,
            pii,
            principal,
            screen.counts,
            blocked=len(citations) < len(evidence.citations)
            or len(sources) < len(evidence.sources),
            boundary="response",
            request_id=request_id,
            doc_ids=[c.document_id for c in evidence.citations],
        )
    return Evidence.model_validate(
        {
            **evidence.model_dump(),
            "citations": [c.model_dump() for c in citations],
            "sources": sources,
        }
    )


async def audit_evidence(
    audit: AuditLogger | None,
    principal: Principal,
    document_ids: Iterable[str],
    *,
    as_of: date | None,
    request_id: str | None,
    channel: Channel,
) -> None:
    """Record that authorized evidence is about to be released, before it leaves.

    The final ``QUERY`` record still gates the answer; this one gates the earlier streaming
    ``evidence`` event so a failed audit write discloses nothing."""
    if audit is None:
        return
    ids = audit_doc_ids(document_ids)
    await audit.arecord(
        AuditEventType.QUERY,
        principal=principal,
        request_id=audit_request_id(request_id),
        as_of=as_of,
        doc_ids=ids,
        outcome="evidence_disclosed",
        citation_count=len(ids),
        decisions={"channel": channel},
    )


async def audit_query(
    audit: AuditLogger | None,
    principal: Principal,
    answer: Answer,
    query: QueryRequest,
    *,
    request_id: str | None,
    channel: Channel,
) -> None:
    """Record a ``QUERY`` event. Awaited before the answer is released, so a failed audit
    write means the caller never sees an unaudited answer."""
    if audit is None:
        return
    await audit.arecord(
        AuditEventType.QUERY,
        principal=principal,
        request_id=audit_request_id(request_id),
        as_of=query.as_of,
        doc_ids=audit_doc_ids(citation.document_id for citation in answer.citations),
        outcome="abstained" if answer.abstained else "answered",
        citation_count=len(answer.citations),
        abstained=answer.abstained,
        latency_ms=answer.retrieval_ms + answer.generation_ms,
        decisions={"profile": answer.profile.value, "channel": channel},
    )
