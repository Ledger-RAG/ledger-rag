"""One closed classification of dependency failures, shared by REST statuses and SSE errors."""

from dataclasses import dataclass

import httpx
import structlog

from ledger_rag.core.models import StreamErrorCode
from ledger_rag.generation.providers import ProviderError
from ledger_rag.observability.audit import AuditWriteError
from ledger_rag.orchestration.crag import CragError
from ledger_rag.retrieval.qdrant import RetrievalError

logger = structlog.get_logger()


@dataclass(frozen=True)
class Failure:
    code: StreamErrorCode
    status: int
    detail: str
    retry_after: int | None = None

    @property
    def headers(self) -> dict[str, str]:
        return {} if self.retry_after is None else {"Retry-After": str(self.retry_after)}


def classify(exc: BaseException) -> Failure:
    """The client-safe view of ``exc``; its message never leaves the server."""
    if isinstance(exc, ProviderError):
        if exc.kind == "rate_limited":
            return Failure("rate_limited", 503, "Language model is rate limited", 5)
        if exc.kind == "unavailable":
            return Failure("upstream_unavailable", 503, "Language model is unavailable", 5)
        return Failure("upstream_error", 502, "Language model request failed")
    if isinstance(exc, RetrievalError):
        if exc.reason == "write_conflict":
            return Failure(
                "retrieval_unavailable", 409, "The document changed meanwhile; check and resend it"
            )
        return Failure("retrieval_unavailable", 503, "Retrieval dependency failed", 5)
    if isinstance(exc, (CragError, httpx.HTTPError)):
        return Failure("upstream_error", 502, "Upstream service failed")
    if isinstance(exc, TimeoutError):
        return Failure("deadline", 504, "Query deadline exceeded")
    if isinstance(exc, AuditWriteError):
        return Failure("audit_unavailable", 500, "Audit log unavailable")
    return Failure("internal", 500, "Internal service failure")


def log_failure(event: str, exc: BaseException, failure: Failure) -> None:
    extra: dict[str, object] = {}
    if isinstance(exc, ProviderError):
        # ProviderError messages are sanitized by contract and carry the setup hint.
        extra = {"kind": exc.kind, "upstream_status": exc.status, "reason": str(exc)}
    elif isinstance(exc, RetrievalError):
        # Content-free by contract; without it a misconfigured index is only a bare 503.
        extra = {"reason": exc.reason, "detail": str(exc)}
    logger.error(event, error_class=type(exc).__name__, code=failure.code, **extra)
