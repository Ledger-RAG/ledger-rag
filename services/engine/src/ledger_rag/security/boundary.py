"""Trust-boundary helpers shared by the REST API, MCP adapter, voice gateway and service.

Builds the PII redactor and audit logger from ``Settings`` and shapes what crosses each
boundary: question and history text on the way in, documents at ingestion, answers on the
way out. Audit entries carry kinds, counts, fixed codes and normalized identifiers only;
matched values, prompts and answers never reach the log (AGENTS.md).
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from fastapi import HTTPException

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Answer, Principal, QueryRequest
from ledger_rag.observability.audit import (
    MAX_DOC_IDS,
    AuditEventType,
    AuditLogger,
    JsonlFileAuditSink,
    is_audit_token,
)
from ledger_rag.security.auth import Authenticator
from ledger_rag.security.pii import PiiKind, PiiMode, PiiPolicy, PiiRedactor

Boundary = Literal["query", "ingest", "response"]
Channel = Literal["rest", "stream", "mcp", "voice"]
_REQUEST_ID = re.compile(r"^[0-9a-fA-F][0-9a-fA-F\-]{7,63}$")
BLOCKED_DETAIL = "Request blocked by PII policy"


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
        value = (
            raw
            if is_audit_token(raw)
            else f"sha256-{hashlib.sha256(raw.encode()).hexdigest()[:24]}"
        )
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


async def authenticate_audited(
    auth: Authenticator,
    audit: AuditLogger | None,
    authorization: str | None,
    *,
    request_id: str | None,
) -> Principal:
    """Authenticate; record a rejection as ``AUTH_FAILURE`` without the credential."""
    try:
        return await auth.authenticate(authorization)
    except HTTPException as error:
        code = auth_failure_code(error, had_credentials=bool(authorization))
        if audit is not None and code is not None:
            await audit.arecord(
                AuditEventType.AUTH_FAILURE,
                request_id=audit_request_id(request_id),
                outcome=code,
            )
        raise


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
    await record_pii(
        audit, pii, principal, totals, blocked=blocked, boundary="query", request_id=request_id
    )
    if blocked:
        return ScreenedQuery(query, blocked=True)
    return ScreenedQuery(
        query.model_copy(
            update={
                "question": question.text,
                "history": [
                    message.model_copy(update={"content": result.text})
                    for message, result in zip(query.history, history, strict=True)
                ],
            }
        )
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
