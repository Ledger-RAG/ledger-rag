import json
import os
import threading
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from ledger_rag.core.models import Principal
from ledger_rag.observability.audit import (
    GENESIS_HASH,
    AuditEventType,
    AuditLogger,
    AuditSink,
    AuditWriteError,
    InMemoryAuditSink,
    JsonlFileAuditSink,
    verify_audit_chain,
    verify_audit_file,
)

PRINCIPAL = Principal(subject="user-1", tenant_id="acme", roles=["reader"], groups=["analyst"])
KEY = b"0123456789abcdef-test-key"
REQ_1 = "3f2c9d1e-8a4b-4c5d-9e6f-0123456789ab"
REQ_2 = "7b1d2c3e-4f5a-4b6c-8d7e-9f0a1b2c3d4e"


def fixed_clock() -> datetime:
    return datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def populate(logger: AuditLogger) -> None:
    logger.query(
        PRINCIPAL,
        request_id=REQ_1,
        as_of=date(2024, 3, 31),
        doc_ids=["aapl-10k-2023", "msft-10k-2023", "aapl-10k-2023"],
        citation_count=2,
        abstained=False,
        latency_ms=812.3456,
        decisions={"profile": "chat", "reranked": True, "hits": 8},
    )
    logger.document_mutation(AuditEventType.DOCUMENT_INGEST, PRINCIPAL, doc_ids=["doc-9"])
    logger.document_mutation(AuditEventType.ACL_CHANGE, PRINCIPAL, doc_ids=["doc-9"])
    logger.document_mutation(AuditEventType.DOCUMENT_DELETE, PRINCIPAL, doc_ids=["doc-9"])
    logger.auth_failure("invalid_token", request_id=REQ_2)
    logger.pii_redaction(PRINCIPAL, {"ssn": 1, "email": 2}, mode="redact", request_id=REQ_1)
    logger.rate_limited(PRINCIPAL, bucket="chat", scope="tenant")


def test_chain_links_and_verifies() -> None:
    sink = InMemoryAuditSink()
    logger = AuditLogger(sink, clock=fixed_clock)
    populate(logger)
    entries = [json.loads(line) for line in sink.lines]
    assert [e["seq"] for e in entries] == list(range(7))
    assert entries[0]["prev_hash"] == GENESIS_HASH
    for before, after in zip(entries, entries[1:], strict=False):
        assert after["prev_hash"] == before["entry_hash"]
    result = verify_audit_chain(sink.lines)
    assert result.valid and result.entries == 7
    assert result.head_hash == logger.head_hash
    assert bool(result)


def test_query_entry_content_is_metadata_only() -> None:
    sink = InMemoryAuditSink()
    AuditLogger(sink, clock=fixed_clock).query(
        PRINCIPAL,
        request_id=REQ_1,
        as_of=date(2024, 3, 31),
        doc_ids=["a", "b", "a"],
        citation_count=3,
        abstained=True,
        latency_ms=12.34567,
    )
    entry = json.loads(sink.lines[0])
    assert entry["tenant_id"] == "acme"
    assert entry["subject"] == "user-1"
    assert entry["roles"] == ["reader"]
    assert entry["as_of"] == "2024-03-31"
    assert entry["doc_ids"] == ["a", "b"]
    assert entry["outcome"] == "abstained"
    assert entry["abstained"] is True
    assert entry["latency_ms"] == 12.346
    assert entry["timestamp"] == "2026-11-30T12:00:00.000+00:00"
    assert "groups" not in entry


@pytest.mark.parametrize(
    "mutate",
    [
        lambda lines: lines[:2] + lines[3:],  # deletion
        lambda lines: [lines[1], lines[0], *lines[2:]],  # reorder
        lambda lines: [lines[0].replace('"acme"', '"evil"'), *lines[1:]],  # edit
        lambda lines: [*lines[:3], lines[2], *lines[3:]],  # duplicate
    ],
)
def test_tampering_is_detected(mutate: object) -> None:
    sink = InMemoryAuditSink()
    populate(AuditLogger(sink, clock=fixed_clock))
    tampered = mutate(sink.lines)  # type: ignore[operator]
    result = verify_audit_chain(tampered)
    assert not result.valid
    assert result.failed_line is not None
    assert result.reason in {"broken_link", "hash_mismatch", "sequence_gap", "invalid_entry"}


def test_rehashed_edit_still_breaks_next_link() -> None:
    from ledger_rag.observability.audit import AuditEntry, compute_entry_hash

    sink = InMemoryAuditSink()
    populate(AuditLogger(sink, clock=fixed_clock))
    forged = AuditEntry.model_validate_json(sink.lines[1]).model_copy(update={"tenant_id": "evil"})
    forged = forged.model_copy(update={"entry_hash": compute_entry_hash(forged)})
    lines = [sink.lines[0], forged.model_dump_json(), *sink.lines[2:]]
    result = verify_audit_chain(lines)
    assert result.reason == "broken_link"
    assert result.failed_line == 3


def test_truncation_detected_with_anchored_head() -> None:
    sink = InMemoryAuditSink()
    logger = AuditLogger(sink, clock=fixed_clock)
    populate(logger)
    anchor = logger.head_hash
    assert verify_audit_chain(sink.lines, expected_head=anchor).valid
    truncated = verify_audit_chain(sink.lines[:-2], expected_head=anchor)
    assert truncated.reason == "head_mismatch"


def test_segment_verification_with_expected_prev_hash() -> None:
    sink = InMemoryAuditSink()
    populate(AuditLogger(sink, clock=fixed_clock))
    prev = json.loads(sink.lines[2])["entry_hash"]
    assert verify_audit_chain(sink.lines[3:], expected_prev_hash=prev).valid
    assert not verify_audit_chain(sink.lines[3:]).valid


def test_hmac_chain_rejects_unkeyed_recompute() -> None:
    sink = InMemoryAuditSink()
    populate(AuditLogger(sink, hmac_key=KEY, clock=fixed_clock))
    assert verify_audit_chain(sink.lines, hmac_key=KEY).valid
    assert verify_audit_chain(sink.lines).reason == "hash_mismatch"
    assert verify_audit_chain(sink.lines, hmac_key=b"another-key-of-16-bytes").reason == (
        "hash_mismatch"
    )
    with pytest.raises(ValueError, match="16 bytes"):
        AuditLogger(InMemoryAuditSink(), hmac_key=b"short")


# Synthetic credential-shaped values, assembled at runtime so the source holds no
# secret-shaped literal; they exist only to prove the audit log rejects them.
FAKE_OPENAI = "sk-" + "abcdefghijklmnop"
FAKE_AWS = "AKIA" + "IOSFODNN7EXAMPLE"
FAKE_GITHUB = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
FAKE_GITLAB = "glpat-" + "abcdefghijklmnopqrst"
FAKE_SLACK = "xoxb-" + "1234-5678-abcdef"
FAKE_JWT_HEADER = "eyJ" + "hbGciOiJIUzI1NiJ9"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outcome": "What was Apple's revenue in 2023?"},
        {"doc_ids": ["a document passage with spaces"]},
        {"decisions": {"prompt": "x"}},
        {"decisions": {"note": "free text with spaces"}},
        {"decisions": {"api_key": "x"}},
        {"decisions": {"Bad Key": "x"}},
        {"outcome": f"Bearer {FAKE_OPENAI}"},
        {"outcome": f"{FAKE_JWT_HEADER}.payload.sig"},
        {"pii_counts": {"ssn": -1}},
        {"request_id": "req-1 with spaces"},
        {"request_id": "not-hex-zzzz"},
        {"outcome": "Answered"},
        {"outcome": "x" * 41},
        {"outcome": "has-dash"},
        {"subject": FAKE_OPENAI},
        {"subject": FAKE_AWS},
        {"subject": FAKE_GITHUB},
        {"subject": FAKE_GITLAB},
        {"subject": FAKE_SLACK},
        {"subject": FAKE_JWT_HEADER},
        {"subject": "jane.doe@example.com"},
        {"subject": "078-05-1120"},
        {"doc_ids": [FAKE_OPENAI]},
        {"doc_ids": ["jane.doe@example.com"]},
        {"decisions": {"profile": FAKE_SLACK}},
        {"decisions": {"owner": "078-05-1120"}},
        {"decisions": {"owner": "jane@example.com"}},
        {"decisions": {"user_query": "x"}},
        {"decisions": {"auth_token": "x"}},
        {"decisions": {"audio_ref": "x"}},
        {"decisions": {"api_key_id": "x"}},
    ],
)
def test_content_shaped_input_is_rejected_without_echo(kwargs: dict[str, object]) -> None:
    sink = InMemoryAuditSink()
    logger = AuditLogger(sink)
    with pytest.raises(ValueError) as info:
        # A principal would override ``subject``, so identity fields are passed directly.
        principal = None if "subject" in kwargs else PRINCIPAL
        logger.record(AuditEventType.QUERY, principal=principal, **kwargs)  # type: ignore[arg-type]
    message = str(info.value)
    for leaked in ("Apple", "sk-", "passage", "example.com", "078-05", "AKIA", "ghp_"):
        assert leaked not in message
    assert sink.lines == []
    logger.record(AuditEventType.QUERY, principal=PRINCIPAL)  # chain did not advance wrongly
    assert verify_audit_chain(sink.lines).valid


def test_benign_keys_and_identifiers_are_accepted() -> None:
    sink = InMemoryAuditSink()
    AuditLogger(sink).record(
        AuditEventType.QUERY,
        principal=PRINCIPAL,
        request_id=REQ_1,
        doc_ids=["0000320193-23-000106", "aapl-10k-2023", "desk-1"],
        outcome="cost_exceeds_capacity",
        decisions={"context_chunks": 4, "max_tokens": 512, "reranked": True, "profile": "chat"},
    )
    assert verify_audit_chain(sink.lines).valid


def test_helper_validation() -> None:
    logger = AuditLogger(InMemoryAuditSink())
    with pytest.raises(ValueError, match="reason"):
        logger.auth_failure("token was bad")
    with pytest.raises(ValueError, match="reason"):
        logger.auth_failure("Invalid-Token")
    with pytest.raises(ValueError, match="mode"):
        logger.pii_redaction(PRINCIPAL, {}, mode="Redact")
    with pytest.raises(ValueError, match="document mutation"):
        logger.document_mutation(AuditEventType.QUERY, PRINCIPAL, doc_ids=[])


def test_pii_event_records_counts_only() -> None:
    sink = InMemoryAuditSink()
    AuditLogger(sink).pii_redaction(PRINCIPAL, {"ssn": 1}, mode="block", blocked=True)
    entry = json.loads(sink.lines[0])
    assert entry["pii_counts"] == {"ssn": 1}
    assert entry["outcome"] == "blocked"
    assert entry["decisions"] == {"pii_mode": "block"}


def test_file_sink_persists_resumes_and_is_private(tmp_path: Path) -> None:
    path = tmp_path / "audit" / "audit.jsonl"
    first = AuditLogger(JsonlFileAuditSink(path), clock=fixed_clock)
    populate(first)
    assert (path.stat().st_mode & 0o777) == 0o600
    resumed = AuditLogger(JsonlFileAuditSink(path), clock=fixed_clock)
    assert resumed.head_hash == first.head_hash
    resumed.auth_failure("expired_token")
    result = verify_audit_file(path)
    assert result.valid and result.entries == 8
    assert isinstance(JsonlFileAuditSink(path), AuditSink)


def test_file_sink_rejects_corrupt_tail(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    path.write_text("not json\n")
    with pytest.raises(AuditWriteError):
        AuditLogger(JsonlFileAuditSink(path))


def test_file_sink_head_with_long_entry(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AuditLogger(JsonlFileAuditSink(path, fsync=False))
    logger.record(
        AuditEventType.QUERY, principal=PRINCIPAL, doc_ids=[f"d{i:040d}" for i in range(150)]
    )
    assert AuditLogger(JsonlFileAuditSink(path)).head_hash == logger.head_hash


def test_sink_failure_raises_and_does_not_advance_chain() -> None:
    class Flaky:
        def __init__(self) -> None:
            self.fail = True
            self.lines: list[str] = []

        def head(self) -> None:
            return None

        def append(self, line: str) -> None:
            if self.fail:
                raise AuditWriteError("disk full")
            self.lines.append(line)

    sink = Flaky()
    logger = AuditLogger(sink)
    with pytest.raises(AuditWriteError):
        logger.auth_failure("invalid_token")
    sink.fail = False
    logger.auth_failure("invalid_token")
    assert verify_audit_chain(sink.lines).valid
    assert json.loads(sink.lines[0])["seq"] == 0


def test_file_sink_rejects_non_utf8_tail(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    path.write_bytes(b'{"seq": 0}\n\xff\xfe\x80broken\n')
    with pytest.raises(AuditWriteError):
        JsonlFileAuditSink(path).head()
    with pytest.raises(AuditWriteError):
        AuditLogger(JsonlFileAuditSink(path))


def test_failed_fsync_resyncs_instead_of_forking_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AuditLogger(JsonlFileAuditSink(path), clock=fixed_clock)
    logger.auth_failure("invalid_token")
    real_fsync = os.fsync
    calls = {"n": 0}

    def flaky_fsync(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(5, "EIO")  # the bytes were written but durability is unknown
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", flaky_fsync)
    with pytest.raises(AuditWriteError):
        logger.auth_failure("expired_token")
    logger.auth_failure("revoked_token")
    result = verify_audit_file(path)
    assert result.valid, result.reason
    assert result.entries == 3
    assert result.head_hash == logger.head_hash


def test_failed_append_resyncs_for_sinks_without_locking() -> None:
    class LandsThenFails(InMemoryAuditSink):
        fail = True

        def append(self, line: str) -> None:
            super().append(line)
            if self.fail:
                self.fail = False
                raise AuditWriteError("ack lost")

    sink = LandsThenFails()
    logger = AuditLogger(sink)
    with pytest.raises(AuditWriteError):
        logger.auth_failure("invalid_token")
    logger.auth_failure("invalid_token")
    assert verify_audit_chain(sink.lines).valid
    assert [json.loads(line)["seq"] for line in sink.lines] == [0, 1]


def test_two_writers_share_one_chain(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    loggers = [AuditLogger(JsonlFileAuditSink(path, fsync=False)) for _ in range(2)]

    def write(logger: AuditLogger) -> None:
        for _ in range(25):
            logger.auth_failure("invalid_token")

    threads = [threading.Thread(target=write, args=(logger,)) for logger in loggers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    result = verify_audit_file(path)
    assert result.valid, result.reason
    assert result.entries == 50


async def test_async_record() -> None:
    sink = InMemoryAuditSink()
    entry = await AuditLogger(sink).arecord(
        AuditEventType.QUERY, principal=PRINCIPAL, outcome="answered"
    )
    assert entry.seq == 0
    assert verify_audit_chain(sink.lines).valid


def test_invalid_lines_report_line_number_without_content() -> None:
    result = verify_audit_chain(['{"secret": "hunter2"}'])
    assert result.reason == "invalid_entry"
    assert result.failed_line == 1
    assert "hunter2" not in result.model_dump_json()


def test_empty_log_is_valid() -> None:
    result = verify_audit_chain([])
    assert result.valid and result.entries == 0 and result.head_hash == GENESIS_HASH
