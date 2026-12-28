"""Tamper-evident, append-only compliance audit trail.

Each entry stores ``prev_hash`` (the previous entry's ``entry_hash``) and an ``entry_hash``
over its canonical JSON, so editing, deleting or reordering a record breaks every later link.
An optional HMAC key keeps an attacker who can write the log but lacks the key from
recomputing the chain; anchor the latest hash in an external WORM store to also detect tail
truncation (``expected_head`` in ``verify_audit_chain``).

Audit records are separate from debug telemetry and are shaped to make leaking content hard.
This is a best-effort guard against accidental recording, not a guarantee. Enforced:

- the schema is a closed allowlist with no free-text fields;
- every string is a short identifier without whitespace or control characters;
- ``request_id`` is a UUID or hex-and-dash identifier; ``outcome``, ``reason``, ``mode``,
  ``bucket`` and ``scope`` are lowercase snake_case codes (``^[a-z0-9_]{1,40}$``);
- tenant, subject, role, document id and policy decision strings must not start with a
  well-known credential prefix (``sk-``, ``AKIA``, ``ghp_``, ``glpat-``, ``xoxb-``, ``eyJ``,
  ``Bearer``) or match the deterministic PII detectors (SSN, email, card, IBAN, phone, ...);
- decision keys are short snake_case names, and are rejected when any underscore-separated
  segment is a sensitive word such as ``prompt``, ``query``, ``token``, ``secret``,
  ``password`` or ``audio`` (``max_tokens`` and ``context_chunks`` are fine).

Not enforced: a short opaque value that merely looks like an identifier can still carry
content, so callers must pass identifiers and fixed codes only (AGENTS.md: never log
credentials, raw financial documents, prompts or audio). Failures to persist raise
``AuditWriteError``; there is no silent drop. ``JsonlFileAuditSink`` serializes writers with
an exclusive ``flock`` and the logger re-reads the chain head under that lock, so several
processes sharing one file extend a single chain, and a failed write resynchronizes the chain
from the sink on the next record instead of forking it.
"""

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import hmac
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Protocol, Self, runtime_checkable

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from ledger_rag.core.models import Principal
from ledger_rag.security.pii import PiiRedactor

GENESIS_HASH = "0" * 64
MAX_DOC_IDS = 200
MAX_DECISIONS = 16
# Identifiers only: no whitespace or control characters, so prose cannot be recorded.
_TOKEN = re.compile(r"^[^\s\x00-\x1f\x7f]{1,256}$")
# Well-known credential prefixes, at the start of a value or after a non-alphanumeric.
_SECRET_PREFIX = re.compile(r"(?<![A-Za-z0-9])(?:sk-|AKIA|ghp_|glpat-|xoxb-|eyJ|(?i:bearer))")
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_CODE_PATTERN = r"^[a-z0-9_]{1,40}$"
_CODE = re.compile(_CODE_PATTERN)
_REQUEST_ID_PATTERN = r"^[0-9a-fA-F][0-9a-fA-F\-]{7,63}$"
_REQUEST_ID = re.compile(_REQUEST_ID_PATTERN)
# Whole snake_case segments, so ``max_tokens`` and ``context_chunks`` stay allowed.
_FORBIDDEN_SEGMENTS = frozenset(
    {
        "prompt", "prompts", "query", "queries", "question", "answer", "text", "content",
        "body", "passage", "quote", "secret", "secrets", "token", "password", "passwords",
        "credential", "credentials", "authorization", "audio", "transcript", "apikey",
    }
)  # fmt: skip
_PII = PiiRedactor()
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class AuditEventType(StrEnum):
    QUERY = "query"
    DOCUMENT_INGEST = "document_ingest"
    ACL_CHANGE = "acl_change"
    DOCUMENT_DELETE = "document_delete"
    AUTH_FAILURE = "auth_failure"
    PII_REDACTION = "pii_redaction"
    RATE_LIMITED = "rate_limited"
    AUDIT_RECOVERY = "audit_recovery"


class AuditWriteError(RuntimeError):
    """The sink could not durably record an entry; callers must not proceed silently."""


def _forbidden_key(key: str) -> bool:
    segments = key.split("_")
    if any(segment in _FORBIDDEN_SEGMENTS for segment in segments):
        return True
    return any(a == "api" and b == "key" for a, b in zip(segments, segments[1:], strict=False))


def _check_token(value: str) -> str:
    if not _TOKEN.match(value) or _SECRET_PREFIX.search(value) or _PII.count(value):
        raise ValueError("Audit values must be short identifiers, not free text or credentials")
    return value


def is_audit_token(value: str) -> bool:
    """True when ``value`` may be recorded as an identifier (no whitespace, credentials, PII)."""
    try:
        _check_token(value)
    except ValueError:
        return False
    return True


_PSEUDONYM_PREFIXES = ("sha256-", "hmac-")


def pseudonymize_identifier(value: str, key: bytes | None = None) -> str:
    """``value`` when it is a plain audit token, else a stable digest.

    Email-shaped OIDC subjects and similar claims are valid identities but not loggable
    identifiers; the digest keeps them correlatable without writing the raw value. With a
    ``key`` the digest is an HMAC (``hmac-<hex>``), so a log reader cannot confirm a guessed
    identity by hashing it. A raw value that already looks like a pseudonym is digested
    too, so it can never pass as one.
    """
    if is_audit_token(value) and not value.startswith(_PSEUDONYM_PREFIXES):
        return value
    if key is not None:
        return f"hmac-{hmac.new(key, value.encode(), hashlib.sha256).hexdigest()[:32]}"
    return f"sha256-{hashlib.sha256(value.encode()).hexdigest()[:24]}"


Token = Annotated[str, AfterValidator(_check_token)]
Code = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
RequestId = Annotated[str, StringConstraints(pattern=_REQUEST_ID_PATTERN)]
DecisionValue = str | int | bool


class AuditEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    seq: int = Field(ge=0)
    timestamp: str
    event_type: AuditEventType
    tenant_id: Token | None = None
    subject: Token | None = None
    roles: list[Token] = Field(default_factory=list, max_length=32)
    request_id: RequestId | None = None
    as_of: date | None = None
    doc_ids: list[Token] = Field(default_factory=list, max_length=MAX_DOC_IDS)
    outcome: Code | None = None
    citation_count: int | None = Field(default=None, ge=0)
    abstained: bool | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    pii_counts: dict[str, int] = Field(default_factory=dict, max_length=16)
    decisions: dict[str, DecisionValue] = Field(default_factory=dict, max_length=MAX_DECISIONS)
    prev_hash: str = Field(pattern=_SHA256_HEX.pattern)
    entry_hash: str = Field(pattern=_SHA256_HEX.pattern)

    @field_validator("decisions")
    @classmethod
    def _decisions_are_tokens(cls, value: dict[str, DecisionValue]) -> dict[str, DecisionValue]:
        for key, item in value.items():
            if not _KEY.match(key) or _forbidden_key(key):
                raise ValueError("Audit decision keys must be short snake_case metadata names")
            if isinstance(item, str):
                _check_token(item)
        return value

    @field_validator("pii_counts")
    @classmethod
    def _pii_counts_shape(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not _KEY.match(kind) or count < 0 for kind, count in value.items()):
            raise ValueError("PII counts must map kind names to non-negative integers")
        return value


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def _digest(payload: Mapping[str, Any], hmac_key: bytes | None) -> str:
    data = _canonical(payload)
    if hmac_key is None:
        return hashlib.sha256(data).hexdigest()
    return hmac.new(hmac_key, data, hashlib.sha256).hexdigest()


def compute_entry_hash(entry: AuditEntry, hmac_key: bytes | None = None) -> str:
    return _digest(entry.model_dump(mode="json", exclude={"entry_hash"}), hmac_key)


# --- sinks ------------------------------------------------------------------------------


class ChainHead(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    entry_hash: str


@runtime_checkable
class AuditSink(Protocol):
    """Append-only destination. Implement for S3 Object Lock, a WORM bucket or a SIEM."""

    def head(self) -> ChainHead | None:
        """Last durably stored entry, used to resume the chain after a restart."""
        ...

    def append(self, line: str) -> None:
        """Durably store one JSON line or raise. Must not rewrite earlier records."""
        ...


class InMemoryAuditSink:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def head(self) -> ChainHead | None:
        if not self.lines:
            return None
        last = json.loads(self.lines[-1])
        return ChainHead(seq=last["seq"], entry_hash=last["entry_hash"])

    def append(self, line: str) -> None:
        self.lines.append(line)


class JsonlFileAuditSink:
    """Append-only JSONL file, mode 0600. ``fsync`` trades throughput for durability.

    ``exclusive()`` holds an advisory ``flock`` (reentrant within a process) so the logger can
    read the head and append as one step even when several processes share the file."""

    def __init__(self, path: Path | str, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.fsync = fsync
        self._guard = threading.RLock()
        self._fd: int | None = None
        self._depth = 0
        # Bytes quarantined from a torn final line and not yet noted in the chain.
        self.recovered_bytes = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.close(fd)

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        with self._guard:
            if self._depth == 0:
                try:
                    fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                except OSError as exc:
                    raise AuditWriteError("Audit sink lock failed") from exc
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except OSError as exc:
                    os.close(fd)
                    raise AuditWriteError("Audit sink lock failed") from exc
                self._fd = fd
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0 and self._fd is not None:
                    fd, self._fd = self._fd, None
                    os.close(fd)  # closing releases the flock

    def head(self) -> ChainHead | None:
        with self.exclusive():
            try:
                self._quarantine_torn_tail()
            except OSError as exc:
                raise AuditWriteError("Audit file tail could not be repaired") from exc
            last = self._last_line()
        if last is None:
            return None
        try:
            entry = AuditEntry.model_validate_json(last)
        except ValidationError as exc:
            raise AuditWriteError(
                "Audit file tail is not a valid entry; refusing to extend"
            ) from exc
        return ChainHead(seq=entry.seq, entry_hash=entry.entry_hash)

    def _quarantine_torn_tail(self) -> None:
        """A crash mid-append leaves an unterminated line that was never acknowledged. Move it
        to ``<path>.torn`` so the chain continues; a complete entry only gets its newline.
        Call under ``exclusive``: no writer can be mid-append then."""
        with self.path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            if size == 0:
                return
            handle.seek(size - 1)
            if handle.read(1) == b"\n":
                return
            chunk = 4096
            while True:
                start = max(0, size - chunk)
                handle.seek(start)
                data = handle.read(size - start)
                newline = data.rfind(b"\n")
                if newline != -1 or start == 0:
                    break
                chunk *= 2
        tail = data[newline + 1 :]
        assert self._fd is not None
        try:
            AuditEntry.model_validate_json(tail)
        except ValidationError:
            pass
        else:
            os.write(self._fd, b"\n")
            return
        sidecar = os.open(f"{self.path}.torn", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(sidecar, tail + b"\n")
            os.fsync(sidecar)
        finally:
            os.close(sidecar)
        os.ftruncate(self._fd, size - len(tail))
        self.recovered_bytes += len(tail)
        logging.getLogger(__name__).warning("audit_torn_tail_quarantined bytes=%d", len(tail))

    def writable(self) -> bool:
        """False when the filesystem holding the log is full."""
        return os.statvfs(self.path).f_bavail > 0

    def _last_line(self) -> str | None:
        try:
            return self._read_last_line()
        except UnicodeDecodeError as exc:
            raise AuditWriteError("Audit file tail is not valid UTF-8; refusing to extend") from exc
        except OSError as exc:
            raise AuditWriteError("Audit file tail could not be read") from exc

    def _read_last_line(self) -> str | None:
        size = self.path.stat().st_size
        if size == 0:
            return None
        chunk = 4096
        with self.path.open("rb") as handle:
            while True:
                start = max(0, size - chunk)
                handle.seek(start)
                data = handle.read(size - start).rstrip(b"\n")
                newline = data.rfind(b"\n")
                if newline != -1 or start == 0:
                    return data[newline + 1 :].decode() or None
                chunk *= 2

    def append(self, line: str) -> None:
        payload = (line + "\n").encode()
        try:
            with self.exclusive():
                assert self._fd is not None
                size = os.fstat(self._fd).st_size
                written = os.write(self._fd, payload)
                if written != len(payload):
                    os.ftruncate(self._fd, size)  # remove only our own partial line
                    raise OSError("Short write to audit log")
                if self.fsync:
                    os.fsync(self._fd)
        except OSError as exc:
            raise AuditWriteError("Audit sink write failed") from exc


# --- logger -----------------------------------------------------------------------------


def _code(value: str, field: str) -> str:
    if not _CODE.match(value):
        raise ValueError(f"Audit {field} must be a lowercase snake_case code")
    return value


class AuditLogger:
    """Serializes entries into one hash chain. One logger per sink; share it across requests."""

    def __init__(
        self,
        sink: AuditSink,
        *,
        hmac_key: bytes | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if hmac_key is not None and len(hmac_key) < 16:
            raise ValueError("Audit HMAC key must be at least 16 bytes")
        self.sink = sink
        self._hmac_key = hmac_key
        self._clock = clock
        self._lock = threading.Lock()
        # Sinks that can lock across processes let us re-read the live head on every record.
        self._exclusive: Callable[[], contextlib.AbstractContextManager[None]] | None = getattr(
            sink, "exclusive", None
        )
        self._seq = 0
        self._prev = GENESIS_HASH
        self._sync()
        self._stale = False

    def _sync(self) -> None:
        head = self.sink.head()
        self._seq = 0 if head is None else head.seq + 1
        self._prev = GENESIS_HASH if head is None else head.entry_hash

    @property
    def head_hash(self) -> str:
        return self._prev

    def record(
        self,
        event_type: AuditEventType,
        *,
        principal: Principal | None = None,
        request_id: str | None = None,
        as_of: date | None = None,
        doc_ids: Sequence[str] = (),
        outcome: str | None = None,
        citation_count: int | None = None,
        abstained: bool | None = None,
        latency_ms: float | None = None,
        pii_counts: Mapping[str, int] | None = None,
        decisions: Mapping[str, DecisionValue] | None = None,
        tenant_id: str | None = None,
        subject: str | None = None,
    ) -> AuditEntry:
        """Append one entry. Raises ``ValueError`` for content-shaped input and
        ``AuditWriteError`` when the sink fails; the next call re-reads the head from the sink."""
        roles: list[str] = []
        if principal is not None:
            # Authenticated claims may legitimately be email-shaped (OIDC ``sub``); they are
            # recorded as stable digests. Explicit ``tenant_id``/``subject`` arguments stay
            # strict, so content passed by mistake is still rejected, never hashed.
            key = self._hmac_key
            tenant_id = pseudonymize_identifier(principal.tenant_id, key)
            subject = pseudonymize_identifier(principal.subject, key)
            roles = [pseudonymize_identifier(role, key) for role in principal.roles]
        with self._lock, self._exclusive() if self._exclusive else contextlib.nullcontext():
            # After a failed append the write may or may not have landed (fsync EIO), and
            # another process may have extended the file: trust the sink, not our counters.
            if self._stale or self._exclusive is not None:
                self._stale = True
                self._sync()
                self._stale = False
            recovered = getattr(self.sink, "recovered_bytes", 0)
            if recovered:
                self._append(
                    {
                        "event_type": AuditEventType.AUDIT_RECOVERY,
                        "outcome": "torn_tail",
                        "decisions": {"bytes": recovered},
                    }
                )
                self.sink.recovered_bytes = 0  # type: ignore[attr-defined]
            return self._append(
                {
                    "event_type": event_type,
                    "tenant_id": tenant_id,
                    "subject": subject,
                    "roles": roles,
                    "request_id": request_id,
                    "as_of": as_of,
                    "doc_ids": list(dict.fromkeys(doc_ids)),
                    "outcome": outcome,
                    "citation_count": citation_count,
                    "abstained": abstained,
                    "latency_ms": None if latency_ms is None else round(latency_ms, 3),
                    "pii_counts": dict(pii_counts or {}),
                    "decisions": dict(decisions or {}),
                }
            )

    def _append(self, fields: Mapping[str, Any]) -> AuditEntry:
        """Chain, sign and store one entry. Call with the logger and sink locks held."""
        unsigned = {
            "tenant_id": None,
            "subject": None,
            "roles": [],
            "request_id": None,
            "as_of": None,
            "doc_ids": [],
            "citation_count": None,
            "abstained": None,
            "latency_ms": None,
            "pii_counts": {},
            **fields,
            "seq": self._seq,
            "timestamp": self._clock().astimezone(UTC).isoformat(timespec="milliseconds"),
            "prev_hash": self._prev,
            "entry_hash": GENESIS_HASH,
        }
        try:
            entry = AuditEntry.model_validate(unsigned)
        except ValidationError as exc:
            # Field names only: the rejected value may be the content we refuse to store.
            names = sorted(
                {".".join(map(str, e["loc"][:1])) for e in exc.errors(include_input=False)}
            )
            raise ValueError(f"Invalid audit fields: {', '.join(names)}") from None
        entry = entry.model_copy(update={"entry_hash": compute_entry_hash(entry, self._hmac_key)})
        try:
            self.sink.append(_canonical(entry.model_dump(mode="json")).decode())
        except BaseException:
            self._stale = True
            raise
        self._seq += 1
        self._prev = entry.entry_hash
        return entry

    def healthy(self) -> bool:
        """Whether the sink can be read, extended and has room; used by readiness."""
        try:
            with self._lock:
                self.sink.head()
                writable = getattr(self.sink, "writable", None)
                return writable is None or bool(writable())
        except (AuditWriteError, OSError):
            return False

    async def arecord(self, event_type: AuditEventType, **kwargs: Any) -> AuditEntry:
        """Off-loop variant so fsync does not stall the event loop."""
        try:
            return await asyncio.to_thread(lambda: self.record(event_type, **kwargs))
        except ValueError:
            # Content-shaped fields are a local failure, not an upstream one; callers fail
            # closed on ``AuditWriteError`` and the rejected value is never echoed.
            raise AuditWriteError("Audit entry rejected") from None

    # Typed shortcuts for the events regulators ask for.

    def query(
        self,
        principal: Principal,
        *,
        request_id: str,
        as_of: date | None,
        doc_ids: Sequence[str],
        citation_count: int,
        abstained: bool,
        latency_ms: float,
        decisions: Mapping[str, DecisionValue] | None = None,
    ) -> AuditEntry:
        return self.record(
            AuditEventType.QUERY,
            principal=principal,
            request_id=request_id,
            as_of=as_of,
            doc_ids=doc_ids,
            outcome="abstained" if abstained else "answered",
            citation_count=citation_count,
            abstained=abstained,
            latency_ms=latency_ms,
            decisions=decisions,
        )

    def document_mutation(
        self,
        event_type: AuditEventType,
        principal: Principal,
        *,
        doc_ids: Sequence[str],
        request_id: str | None = None,
        outcome: str = "success",
        decisions: Mapping[str, DecisionValue] | None = None,
    ) -> AuditEntry:
        if event_type not in (
            AuditEventType.DOCUMENT_INGEST,
            AuditEventType.ACL_CHANGE,
            AuditEventType.DOCUMENT_DELETE,
        ):
            raise ValueError("Not a document mutation event")
        return self.record(
            event_type,
            principal=principal,
            request_id=request_id,
            doc_ids=doc_ids,
            outcome=_code(outcome, "outcome"),
            decisions=decisions,
        )

    def auth_failure(
        self, reason: str, *, request_id: str | None = None, tenant_id: str | None = None
    ) -> AuditEntry:
        """``reason`` is a fixed code such as ``invalid_token``; never pass the credential."""
        return self.record(
            AuditEventType.AUTH_FAILURE,
            request_id=request_id,
            tenant_id=tenant_id,
            outcome=_code(reason, "reason"),
        )

    def pii_redaction(
        self,
        principal: Principal,
        counts: Mapping[str, int],
        *,
        mode: str,
        request_id: str | None = None,
        blocked: bool = False,
    ) -> AuditEntry:
        return self.record(
            AuditEventType.PII_REDACTION,
            principal=principal,
            request_id=request_id,
            outcome="blocked" if blocked else "redacted",
            pii_counts=counts,
            decisions={"pii_mode": _code(mode, "mode")},
        )

    def rate_limited(
        self, principal: Principal, *, bucket: str, scope: str, request_id: str | None = None
    ) -> AuditEntry:
        return self.record(
            AuditEventType.RATE_LIMITED,
            principal=principal,
            request_id=request_id,
            outcome="denied",
            decisions={"bucket": _code(bucket, "bucket"), "scope": _code(scope, "scope")},
        )


# --- verification -----------------------------------------------------------------------


class ChainVerification(BaseModel):
    model_config = ConfigDict(frozen=True)

    valid: bool
    entries: int
    head_hash: str
    # 1-based line number and a fixed reason code; never echoes line content.
    failed_line: int | None = None
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.valid

    @classmethod
    def failure(cls, entries: int, head: str, line: int, reason: str) -> Self:
        return cls(valid=False, entries=entries, head_hash=head, failed_line=line, reason=reason)


def verify_audit_chain(
    lines: Iterable[str | bytes],
    *,
    hmac_key: bytes | None = None,
    expected_prev_hash: str = GENESIS_HASH,
    expected_head: str | None = None,
) -> ChainVerification:
    """Recompute every hash and link. Use ``expected_prev_hash`` for a rotated segment and
    ``expected_head`` (anchored externally) to detect truncation of the newest entries."""
    prev = expected_prev_hash
    count = 0
    last_seq: int | None = None
    number = 0
    for number, raw in enumerate(lines, start=1):
        line = raw.decode() if isinstance(raw, bytes) else raw
        if not line.strip():
            continue
        try:
            entry = AuditEntry.model_validate_json(line)
        except ValidationError:
            return ChainVerification.failure(count, prev, number, "invalid_entry")
        if entry.prev_hash != prev:
            return ChainVerification.failure(count, prev, number, "broken_link")
        if last_seq is not None and entry.seq != last_seq + 1:
            return ChainVerification.failure(count, prev, number, "sequence_gap")
        if not hmac.compare_digest(entry.entry_hash, compute_entry_hash(entry, hmac_key)):
            return ChainVerification.failure(count, prev, number, "hash_mismatch")
        prev, last_seq, count = entry.entry_hash, entry.seq, count + 1
    if expected_head is not None and not hmac.compare_digest(prev, expected_head):
        return ChainVerification.failure(count, prev, number, "head_mismatch")
    return ChainVerification(valid=True, entries=count, head_hash=prev)


def verify_audit_file(
    path: Path | str,
    *,
    hmac_key: bytes | None = None,
    expected_prev_hash: str = GENESIS_HASH,
    expected_head: str | None = None,
) -> ChainVerification:
    with Path(path).open(encoding="utf-8") as handle:
        return verify_audit_chain(
            handle,
            hmac_key=hmac_key,
            expected_prev_hash=expected_prev_hash,
            expected_head=expected_head,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m ledger_rag.observability.audit verify <log>``; exit 1 when broken."""
    parser = argparse.ArgumentParser(description="Verify a Ledger audit log.")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--expected-head", help="latest entry hash anchored externally")
    args = parser.parse_args(argv)
    key = os.environ.get("LEDGER_AUDIT_HMAC_KEY")
    result = verify_audit_file(
        args.path, hmac_key=key.encode() if key else None, expected_head=args.expected_head
    )
    print(result.model_dump_json())
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
