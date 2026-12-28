"""Document writes under failure: a write may only ever affect its own document.

Every test runs on the in-memory client and, when ``LEDGER_TEST_QDRANT_URL`` names a
Qdrant server, on that server too (``LEDGER_TEST_QDRANT_PREFIX`` names its collections).
"""

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import date
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from structlog.testing import capture_logs

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Chunk, Principal, QueryRequest
from ledger_rag.core.retry import request_deadline
from ledger_rag.retrieval import qdrant as module
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError

Hook = Callable[..., Awaitable[None]]
READER = Principal(subject="reader", tenant_id="acme")


class Client:
    """A real client whose operations can be delayed or failed by name."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self.real = client
        self.before: dict[str, Hook] = {}
        self.after: dict[str, Hook] = {}
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        operation = getattr(self.real, name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(name)
            if name in self.before:
                await self.before[name](*args, **kwargs)
            result = await operation(*args, **kwargs)
            if name in self.after:
                await self.after[name](*args, **kwargs)
            return result

        return call

    async def close(self) -> None:
        """The fixture owns the connection, which several retrievers share."""


class Backend:
    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        self.client = Client(client)
        self.collection = collection
        self.embedding: Hook | None = None
        self._open: list[QdrantRetriever] = []

    async def retriever(self, **overrides: Any) -> QdrantRetriever:
        """A new instance (process) on the shared collection."""
        settings = Settings(
            **{
                "demo_token": SecretStr("demo-test-token"),
                "retrieval_backend": "qdrant",
                "qdrant_collection": self.collection,
                "qdrant_upsert_batch_size": 2,
                "embedding_api_key": SecretStr("embedding-secret"),
                "embedding_dimensions": 32,
                "embedding_model": "test-embedding",
                "embedding_base_url": "https://embedding.test/v1",
                **overrides,
            }
        )
        store = QdrantRetriever(settings)
        await store._client.close()
        store._client = self.client  # type: ignore[assignment]
        await store._embedding_client.aclose()

        async def embed(request: httpx.Request) -> httpx.Response:
            texts = json.loads(request.content)["input"]
            if self.embedding is not None:
                await self.embedding(texts)
            rows = [{"index": i, "embedding": [1.0] * 32} for i in range(len(texts))]
            return httpx.Response(200, json={"model": "test-embedding", "data": rows})

        store._embedding_client = httpx.AsyncClient(transport=httpx.MockTransport(embed))
        self._open.append(store)
        return store

    async def close(self) -> None:
        self.client.before.clear()
        self.client.after.clear()
        for store in self._open:
            await store.close()


@pytest.fixture(params=["memory", "server"])
async def backend(request: pytest.FixtureRequest) -> AsyncIterator[Backend]:
    if request.param == "memory":
        client, collection = AsyncQdrantClient(":memory:"), "chunks"
    else:
        url = os.environ.get("LEDGER_TEST_QDRANT_URL")
        if not url:
            pytest.skip("LEDGER_TEST_QDRANT_URL is not set")
        prefix = os.environ.get("LEDGER_TEST_QDRANT_PREFIX", "ledger-test")
        client, collection = AsyncQdrantClient(url=url), f"{prefix}-{uuid4().hex[:12]}"
    shared = Backend(client, collection)
    try:
        yield shared
    finally:
        await shared.close()
        if await client.collection_exists(collection):
            await client.delete_collection(collection)
        await client.close()


def version(document: str, words: list[str], *, tenant: str = "acme", **extra: Any) -> list[Chunk]:
    """One document version; like the chunker, an id changes with its text, not its ACL."""
    return [
        Chunk(
            id=f"{tenant}/{document}/{ordinal}/{word}",
            document_id=document,
            tenant_id=tenant,
            title=document,
            text=f"revenue {word}",
            parent_text=f"revenue {word}",
            source=f"https://example.test/{document}",
            published_at=date(2024, 1, 1),
            ordinal=ordinal,
            content_hash=word,
            **extra,
        )
        for ordinal, word in enumerate(words)
    ]


async def texts(store: QdrantRetriever, principal: Principal = READER) -> set[str]:
    search = store.search(QueryRequest(question="revenue", top_k=10), principal)
    hits = await asyncio.wait_for(search, 2)  # a search must never wait for a writer
    return {f"{hit.chunk.document_id}:{hit.chunk.content_hash}" for hit in hits}


def down(*args: Any, **kwargs: Any) -> Awaitable[None]:
    raise ResponseHandlingException(httpx.ConnectError("connection refused"))


def refused(*args: Any, **kwargs: Any) -> Awaitable[None]:
    raise UnexpectedResponse(400, "Bad Request", b"private filing text", httpx.Headers())


async def crash(*args: Any, **kwargs: Any) -> None:
    raise SystemError("process died")


def once(hook: Hook) -> Hook:
    """``hook`` for the first call only; what the hook itself calls passes through."""
    fired = False

    async def first(*args: Any, **kwargs: Any) -> None:
        nonlocal fired
        if not fired:
            fired = True
            await hook(*args, **kwargs)

    return first


async def held(
    backend: Backend, store: QdrantRetriever, chunks: list[Chunk]
) -> tuple[asyncio.Task[None], asyncio.Event]:
    """Start an upload and hold it while its chunks are embedded, until the event is set."""
    embedding, release = asyncio.Event(), asyncio.Event()
    others = backend.embedding

    async def hold(texts: list[str]) -> None:
        if not embedding.is_set() and any(chunks[0].text in text for text in texts):
            embedding.set()
            await release.wait()
        elif others is not None:
            await others(texts)

    backend.embedding = hold
    upload = asyncio.create_task(store.upsert(chunks))
    await asyncio.wait_for(embedding.wait(), 5)
    return upload, release


async def conflict(upload: Awaitable[None]) -> RetrievalError:
    with pytest.raises(RetrievalError, match="send the upload again") as error:
        await asyncio.wait_for(upload, 5)
    assert error.value.reason == "write_conflict"
    return error.value


WRITE_CALLS = ("scroll", "upsert", "set_payload", "count", "delete_payload", "delete")


def only(document: str, hook: Hook) -> Hook:
    """``hook`` for the calls whose filter names ``document``."""

    async def selected(*args: Any, **kwargs: Any) -> None:
        if f"value='{document}'" in repr(kwargs):
            await hook(*args, **kwargs)

    return selected


def hashed(document: str) -> str:
    """A document id as logs show it."""
    return hashlib.sha256(document.encode()).hexdigest()[:12]


async def raw(backend: Backend) -> dict[str, Any]:
    """Everything stored, hidden chunks included."""
    points, _ = await backend.client.real.scroll(backend.collection, limit=1000)
    return {str(point.id): point.payload for point in points}


OLD = ["old1", "old2", "same"]
NEW = ["new1", "new2", "same", "new4"]


@pytest.fixture(autouse=True)
def no_retry_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give up at once; tests of the retries set their own window."""
    monkeypatch.setattr(module, "WRITE_RETRY_SECONDS", 0.0)


@pytest.mark.parametrize("operation", ["upsert", "delete", "set_payload", "delete_payload"])
@pytest.mark.parametrize("fault", [down, refused, crash])
async def test_failed_write_never_stops_other_reads_and_resending_repairs_it(
    backend: Backend, operation: str, fault: Hook
) -> None:
    writer, replica = await backend.retriever(), await backend.retriever()
    await writer.upsert(version("other", ["a"]))
    await writer.upsert(version("doc", OLD))

    backend.client.before[operation] = fault
    with pytest.raises((RetrievalError, SystemError)) as error:
        await writer.upsert(version("doc", NEW))
    assert "private filing text" not in str(error.value)
    backend.client.before.clear()

    restarted = await backend.retriever()
    whole = [{f"doc:{word}" for word in words} for words in (OLD, NEW)]
    for instance in (writer, replica, restarted):
        assert await instance.ready()
        found = await texts(instance)
        assert "other:a" in found
        assert found - {"other:a"} in [set(), *whole], "a mixed document must never be served"

    await restarted.upsert(version("doc", NEW))
    for instance in (writer, replica, restarted):
        assert await texts(instance) == {"other:a", *whole[1]}
    assert await writer.count() == 1 + len(NEW), "leftovers of the failed write are gone"


async def test_failure_before_the_switch_keeps_serving_the_previous_version(
    backend: Backend,
) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", ["old1", "old2"]))
    batches = 0

    async def second_batch_fails(*args: Any, **kwargs: Any) -> None:
        nonlocal batches
        batches += 1
        assert await texts(store) == {"doc:old1", "doc:old2"}
        if batches == 2:
            down()

    backend.client.before["upsert"] = second_batch_fails
    with pytest.raises(RetrievalError):
        await store.upsert(version("doc", ["new1", "new2", "new3"]))
    assert batches == 2
    assert await texts(store) == {"doc:old1", "doc:old2"}


async def test_request_deadline_does_not_abort_a_write_that_has_started(backend: Backend) -> None:
    store, replica = await backend.retriever(), await backend.retriever()
    await store.upsert(version("other", ["a"]))
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(*args: Any, **kwargs: Any) -> None:
        started.set()
        await release.wait()

    backend.client.before["upsert"] = slow
    with capture_logs() as logs, pytest.raises(TimeoutError):
        async with request_deadline(60), asyncio.timeout(None) as deadline:
            upload = asyncio.create_task(store.upsert(version("doc", NEW)))
            await started.wait()
            deadline.reschedule(asyncio.get_running_loop().time())  # expires mid-write
            await upload
    assert [log["event"] for log in logs] == ["qdrant_write_detached"]
    for instance in (store, replica):
        assert await instance.ready()
        assert await texts(instance) == {"other:a"}
    release.set()
    await store.upsert(version("doc", NEW))  # the client re-sends the same upload
    assert await texts(replica) == {"other:a", *(f"doc:{word}" for word in NEW)}


async def test_close_waits_for_a_detached_write(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "WRITE_RETRY_SECONDS", 5.0)
    store = await backend.retriever()
    await store.bootstrap()

    started = asyncio.Event()

    async def slow(*args: Any, **kwargs: Any) -> None:
        started.set()
        await asyncio.sleep(0.2)

    backend.client.before["upsert"] = slow
    upload = asyncio.create_task(store.upsert(version("doc", ["a"])))
    await started.wait()
    upload.cancel()
    with pytest.raises(asyncio.CancelledError):
        await upload
    await store.close()
    assert await texts(await backend.retriever()) == {"doc:a"}


async def test_detached_write_that_fails_is_logged_without_its_content(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = await backend.retriever()
    await store.bootstrap()
    monkeypatch.setattr(module, "WRITE_RETRY_SECONDS", 5.0)  # also how long close() waits
    started, release = asyncio.Event(), asyncio.Event()
    unhandled: list[Any] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: unhandled.append(context))

    async def fail_later(*args: Any, **kwargs: Any) -> None:
        started.set()
        await release.wait()
        raise SystemError("private filing text")

    backend.client.before["upsert"] = fail_later
    with capture_logs() as logs:
        upload = asyncio.create_task(store.upsert(version("doc", ["a"])))
        await started.wait()
        upload.cancel()
        with pytest.raises(asyncio.CancelledError):
            await upload
        release.set()
        await store.close()
    assert [log["event"] for log in logs] == [
        "qdrant_write_detached",
        "qdrant_write_failed",
        "qdrant_write_settled",
    ]
    assert logs[-1]["succeeded"] is False
    assert not unhandled and "private" not in str(logs)


async def test_transient_qdrant_failures_are_retried(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "WRITE_RETRY_SECONDS", 5.0)
    store = await backend.retriever(upstream_retry_base_seconds=0.01)
    await store.upsert(version("doc", OLD))
    failed: set[str] = set()

    def once(name: str, *, lost: bool) -> Hook:
        async def hook(*args: Any, **kwargs: Any) -> None:
            if (name, lost) not in seen:
                seen.add((name, lost))
                failed.add(name)
                down()

        seen: set[tuple[str, bool]] = set()
        return hook

    for name in ("upsert", "delete", "set_payload", "delete_payload"):
        backend.client.before[name] = once(name, lost=False)  # never arrived
        backend.client.after[name] = once(name, lost=True)  # applied, but the reply was lost
    await store.upsert(version("doc", NEW))
    assert failed == {"upsert", "delete", "set_payload", "delete_payload"}
    assert await texts(store) == {f"doc:{word}" for word in NEW}
    assert await store.count() == len(NEW)


async def test_searches_answer_while_an_upload_is_embedded_and_written(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", OLD))
    before = {f"doc:{word}" for word in OLD}

    def blocker() -> tuple[asyncio.Event, asyncio.Event, Hook]:
        reached, release = asyncio.Event(), asyncio.Event()

        async def block(*args: Any, **kwargs: Any) -> None:
            if args[0] != ["revenue"]:  # the search's own embedding passes
                reached.set()
                await release.wait()

        return reached, release, block

    embedding, embedded, backend.embedding = blocker()
    writing, written, backend.client.before["upsert"] = blocker()
    upload = asyncio.create_task(store.upsert(version("doc", NEW)))
    await asyncio.wait_for(embedding.wait(), 5)
    assert await texts(store) == before
    embedded.set()
    await asyncio.wait_for(writing.wait(), 5)
    assert await texts(store) == before
    written.set()
    await upload
    assert await texts(store) == {f"doc:{word}" for word in NEW}


async def test_no_search_during_a_replacement_sees_a_mixed_document(backend: Backend) -> None:
    store, replica = await backend.retriever(), await backend.retriever()
    await store.upsert(version("doc", OLD))
    seen: list[set[str]] = []

    async def look(*args: Any, **kwargs: Any) -> None:
        seen.append(await texts(replica))

    for operation in ("upsert", "delete", "set_payload", "delete_payload"):
        backend.client.before[operation] = backend.client.after[operation] = look
    await store.upsert(version("doc", NEW))
    old, new = ({f"doc:{word}" for word in words} for words in (OLD, NEW))
    order = [("old", old), ("gone", set()), ("new", new)]
    names = [next(name for name, state in order if state == found) for found in seen]
    assert names == sorted(names, key=["old", "gone", "new"].index)
    assert names[0] == "old" and names[-1] == "new"


async def test_overlapping_uploads_of_one_document_end_with_one_complete_version(
    backend: Backend,
) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", OLD))
    results = await asyncio.gather(
        store.upsert(version("doc", NEW)),
        store.upsert(version("doc", ["third", "same"])),
        return_exceptions=True,
    )
    versions = [{f"doc:{word}" for word in words} for words in (NEW, ["third", "same"])]
    [winner] = [index for index, result in enumerate(results) if result is None]
    assert await texts(store) == versions[winner], "the upload that succeeded is the one served"


async def test_another_process_replacing_the_same_document_is_a_reported_conflict(
    backend: Backend,
) -> None:
    store, other = await backend.retriever(), await backend.retriever()
    await store.upsert(version("doc", OLD))
    interfered = False

    async def interfere(*args: Any, **kwargs: Any) -> None:
        nonlocal interfered
        if not interfered:
            interfered = True
            await other.upsert(version("doc", ["same", "theirs"]))

    backend.client.after["upsert"] = interfere
    with pytest.raises(RetrievalError, match="send the upload again") as error:
        await store.upsert(version("doc", NEW))
    assert error.value.reason == "write_conflict"
    backend.client.after.clear()
    assert await texts(store) in [set(), {"doc:same", "doc:theirs"}]
    await store.upsert(version("doc", NEW))
    assert await texts(store) == {f"doc:{word}" for word in NEW}


async def test_acl_change_during_another_process_upload_cannot_leave_mixed_acls(
    backend: Backend,
) -> None:
    store, admin = await backend.retriever(), await backend.retriever()
    await store.upsert(version("doc", OLD))
    changed = False

    async def restrict(*args: Any, **kwargs: Any) -> None:
        nonlocal changed
        if not changed:
            changed = True
            assert await admin.update_document_acl("acme", "doc", ["board"]) > 0

    backend.client.after["upsert"] = restrict
    with pytest.raises(RetrievalError, match="send the upload again"):
        await store.upsert(version("doc", NEW))
    backend.client.after.clear()
    assert await texts(store) == set(), "the restricted document must not reopen"


# --- A write never undoes a newer one ---------------------------------------------------
# ``other_process`` runs the second operation from another instance on the same collection.

processes = pytest.mark.parametrize("other_process", [False, True], ids=["same", "other"])


@processes
@pytest.mark.parametrize("words", [NEW, OLD], ids=["new-text", "same-text"])
@pytest.mark.parametrize("change", ["restrict", "widen", "restrict-and-reopen", "delete"])
async def test_admin_change_during_an_upload_is_never_undone(
    backend: Backend, change: str, words: list[str], other_process: bool
) -> None:
    store = await backend.retriever()
    admin = await backend.retriever() if other_process else store
    before, uploaded, final = {
        "restrict": ([], [], ["board"]),
        "widen": (["board"], ["board"], []),
        "restrict-and-reopen": ([], ["board"], []),
        "delete": ([], [], None),
    }[change]
    await store.upsert(version("doc", OLD, allowed_groups=before))
    resend = version("doc", words, allowed_groups=uploaded)
    upload, release = await held(backend, store, resend)

    if final is None:
        assert await admin.delete_document("acme", "doc") == len(OLD)
    else:
        if change == "restrict-and-reopen":  # ends as it began, but was still decided later
            await admin.update_document_acl("acme", "doc", ["board"])
        assert await admin.update_document_acl("acme", "doc", final) == len(OLD)
    decided = await raw(backend)
    release.set()
    await conflict(upload)
    assert await raw(backend) == decided, "the store is as the admin left it"
    assert await texts(store) == ({f"doc:{word}" for word in OLD} if final == [] else set())

    await store.upsert(resend)  # a new request, made after the change
    board = READER.model_copy(update={"groups": ["board"]})
    assert await texts(store, board) == {f"doc:{word}" for word in words}


@processes
@pytest.mark.parametrize("newer", [["third", "same"], OLD], ids=["new-text", "as-before"])
async def test_older_upload_finishing_last_does_not_replace_the_newer_one(
    backend: Backend, newer: list[str], other_process: bool
) -> None:
    store = await backend.retriever()
    second = await backend.retriever() if other_process else store
    await store.upsert(version("doc", OLD))
    older, release = await held(backend, store, version("doc", NEW))
    await second.upsert(version("doc", newer))
    release.set()
    await conflict(older)
    assert await texts(store) == {f"doc:{word}" for word in newer}
    assert await store.interrupted_writes() == []


@pytest.mark.parametrize("change", ["delete", "restrict"])
async def test_admin_change_during_a_first_upload_wins(backend: Backend, change: str) -> None:
    store = await backend.retriever()
    upload, release = await held(backend, store, version("doc", NEW))
    if change == "delete":
        assert await store.delete_document("acme", "doc") == 0
    else:
        assert await store.update_document_acl("acme", "doc", ["board"]) == 0
    release.set()
    await conflict(upload)
    assert await raw(backend) == {}
    await store.upsert(version("doc", NEW))
    assert await texts(store) == {f"doc:{word}" for word in NEW}


async def test_uploads_and_changes_of_other_documents_do_not_conflict(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("kept", ["k"]) + version("gone", ["g"]))
    first, release_first = await held(backend, store, version("a", ["a1", "a2"]))
    second, release_second = await held(backend, store, version("b", ["b1"]))
    foreign, release_foreign = await held(backend, store, version("a", ["f1"], tenant="globex"))
    await store.delete_document("acme", "gone")
    await store.update_document_acl("acme", "kept", [])
    for release in (release_foreign, release_second, release_first):
        release.set()
    await asyncio.gather(first, second, foreign)
    assert await texts(store) == {"kept:k", "a:a1", "a:a2", "b:b1"}


async def test_running_uploads_are_forgotten_however_they_end(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("done", ["a"]))
    cancelled, _ = await held(backend, store, version("cancelled", ["b"]))
    failed, release = await held(backend, store, version("failed", ["c"]))
    assert len(store._uploads) == 2
    cancelled.cancel()
    backend.client.before["upsert"] = refused
    release.set()
    await asyncio.gather(cancelled, failed, return_exceptions=True)
    assert not store._uploads


@pytest.mark.parametrize("change", ["restrict", "delete"])
async def test_admin_change_between_any_two_steps_of_another_process_wins(
    backend: Backend, change: str
) -> None:
    """The change lands before the n-th call of a running replacement, for every n."""
    store, admin = await backend.retriever(), await backend.retriever()
    outcomes = []
    step = 0
    while True:
        step += 1
        name = f"doc{step}"
        await store.upsert(version(name, OLD))
        upload, release = await held(backend, store, version(name, NEW))
        backend.client.calls.clear()
        changed = False

        async def act(*args: Any, name: str = name, step: int = step, **kwargs: Any) -> None:
            nonlocal changed
            if not changed and len(backend.client.calls) == step:
                changed = True
                if change == "delete":
                    assert await admin.delete_document("acme", name) > 0
                else:
                    assert await admin.update_document_acl("acme", name, ["board"]) > 0

        for operation in WRITE_CALLS:
            backend.client.before[operation] = act
        release.set()
        [error] = await asyncio.gather(upload, return_exceptions=True)
        backend.client.before.clear()
        if not changed:
            assert error is None
            break
        assert error is None or getattr(error, "reason", None) == "write_conflict"
        outcomes.append(error is None)
        await admin.finish_interrupted_writes()
        assert await texts(store) == set(), f"undone by the upload when made at step {step}"
        if change == "delete":
            assert await store.count_document("acme", name) == 0
        await store.delete_document("acme", name)
    assert outcomes[0] is False and outcomes[-1] is True
    assert outcomes == sorted(outcomes), "only a change made after publication lets it succeed"


@pytest.mark.parametrize("dies", [False, True])
async def test_document_hidden_by_another_process_before_publication_is_a_conflict(
    backend: Backend, dies: bool
) -> None:
    """The other process takes the document between this one's last check and its publication."""
    store, other = await backend.retriever(), await backend.retriever()
    await store.upsert(version("doc", OLD))

    async def take_over(*args: Any, **kwargs: Any) -> None:
        if dies:
            backend.client.after["set_payload"] = crash
            with pytest.raises(SystemError):
                await other.upsert(version("doc", ["theirs", "same"]))
            backend.client.after.clear()
        else:
            await other.upsert(version("doc", ["theirs", "same"]))

    backend.client.before["delete_payload"] = once(take_over)
    await conflict(store.upsert(version("doc", NEW)))
    backend.client.before.clear()
    assert await texts(store) == (set() if dies else {"doc:theirs", "doc:same"})
    await store.upsert(version("doc", NEW))
    assert await texts(store) == {f"doc:{word}" for word in NEW}


# --- A batch is written, and recovered, one document at a time --------------------------


async def test_batch_that_dies_at_any_step_is_settled_per_document(backend: Backend) -> None:
    """The process dies before its n-th call, for every n; that is also just after the last."""
    store, operator = await backend.retriever(), await backend.retriever()
    step = 0
    while True:
        step += 1
        x, y = f"x{step}", f"y{step}"
        await store.upsert(version(x, ["x1", "same"]) + version(y, ["y1", "same"]))
        backend.client.calls.clear()

        async def die(*args: Any, step: int = step, **kwargs: Any) -> None:
            calls = [name for name in backend.client.calls if name in WRITE_CALLS]
            if len(calls) == step:
                raise SystemError("process died")

        backend.client.before.update(dict.fromkeys(WRITE_CALLS, die))
        batch = version(x, ["x2", "same"]) + version(y, ["y2", "same"])
        [error] = await asyncio.gather(store.upsert(batch), return_exceptions=True)
        backend.client.before.clear()

        left = await operator.finish_interrupted_writes()
        assert not any(write.complete for write in left), "complete versions are published"
        found = await texts(store)
        for name in (x, y):
            whole = [{f"{name}:{name[0]}{number}", f"{name}:same"} for number in (1, 2)]
            hidden = [write.document_id for write in left if not write.served]
            seen = {text for text in found if text.startswith(f"{name}:")}
            assert seen in whole or (not seen and name in hidden), f"step {step}: {name} is {seen}"
        if error is None:
            break
        await store.upsert(batch)
        assert await operator.interrupted_writes() == []
        assert await texts(store) == {f"{x}:x2", f"{x}:same", f"{y}:y2", f"{y}:same"}
        await store.delete_document("acme", x)
        await store.delete_document("acme", y)
    assert step > 10


async def test_finishing_documents_that_share_a_write_id(backend: Backend) -> None:
    store, operator = await backend.retriever(), await backend.retriever()
    await store.upsert(version("x", ["x1", "x2"]) + version("y", ["y1", "y2"]))
    await backend.client.real.set_payload(
        backend.collection, payload={module.PENDING_KEY: "w:2"}, points=models.Filter(), wait=True
    )
    assert await texts(store) == set()
    assert await operator.finish_interrupted_writes() == []
    assert await texts(store) == {"x:x1", "x:x2", "y:y1", "y:y2"}


async def test_document_that_cannot_be_settled_does_not_stop_the_others(backend: Backend) -> None:
    store, operator = await backend.retriever(), await backend.retriever()
    for name in ("x", "y"):
        backend.client.before["delete_payload"] = crash
        with pytest.raises(SystemError):
            await store.upsert(version(name, ["a", "b"]))
    backend.client.before["delete_payload"] = only("x", refused)
    with capture_logs() as logs:
        left = await operator.finish_interrupted_writes()
    assert [(write.document_id, write.complete) for write in left] == [("x", True)]
    assert await texts(store) == {"y:a", "y:b"}
    [log] = [log for log in logs if log["event"] == "qdrant_write_failed"]
    assert log["reason"] == "index_rejected" and hashed("x") in log["detail"]
    backend.client.before.clear()
    assert await operator.finish_interrupted_writes() == []
    assert await texts(store) == {"x:a", "x:b", "y:a", "y:b"}


@pytest.mark.parametrize("loser", ["x", "y"])
async def test_conflict_on_one_document_does_not_affect_the_rest_of_its_batch(
    backend: Backend, loser: str
) -> None:
    store, admin = await backend.retriever(), await backend.retriever()
    await store.upsert(version("x", ["x1"]) + version("y", ["y1"]))
    batch = version("x", ["x2"]) + version("y", ["y2"])
    upload, release = await held(backend, store, batch)
    await admin.update_document_acl("acme", loser, ["board"])
    release.set()
    with capture_logs() as logs:
        error = await conflict(upload)
    winner = "y" if loser == "x" else "x"
    assert error.documents == (("acme", loser),)
    assert hashed(loser) in str(error) and hashed(winner) not in str(error)
    assert await texts(store) == {f"{winner}:{winner}2"}
    board = READER.model_copy(update={"groups": ["board"]})
    assert await texts(store, board) == {f"{winner}:{winner}2", f"{loser}:{loser}1"}
    assert [log["event"] for log in logs] == ["qdrant_write_failed"]
    await store.upsert(batch)
    assert await texts(store) == {"x:x2", "y:y2"}


@pytest.mark.parametrize("fault", [refused, down])
async def test_failure_on_one_document_does_not_affect_the_rest_of_its_batch(
    backend: Backend, fault: Hook
) -> None:
    store = await backend.retriever()
    await store.upsert(version("x", ["x1"]) + version("y", ["y1"]))
    batch = version("x", ["x2"]) + version("y", ["y2"])
    backend.client.before["set_payload"] = only("x", fault)
    with pytest.raises(RetrievalError) as error:
        await store.upsert(batch)
    backend.client.before.clear()
    assert error.value.documents == (("acme", "x"),)
    assert error.value.reason == ("index_rejected" if fault is refused else "index_unavailable")
    assert await texts(store) == {"x:x1", "y:y2"}
    await store.upsert(batch)
    assert await texts(store) == {"x:x2", "y:y2"}


async def test_outage_stops_a_batch_and_reports_every_unwritten_document(
    backend: Backend,
) -> None:
    store = await backend.retriever()
    names = ["w", "x", "y", "z"]
    await store.upsert([chunk for name in names for chunk in version(name, ["old"])])

    async def outage(*args: Any, **kwargs: Any) -> None:
        for operation in ("get_collection", *WRITE_CALLS):
            backend.client.before[operation] = down
        down()

    backend.client.before["set_payload"] = only("x", outage)
    batch = [chunk for name in names for chunk in version(name, ["new"])]
    with pytest.raises(RetrievalError) as error:
        await store.upsert(batch)
    calls = backend.client.calls.copy()
    backend.client.before.clear()
    assert error.value.reason == "index_unavailable"
    assert [document for _, document in error.value.documents] == ["x", "y", "z"]
    assert calls[-2:] == ["set_payload", "get_collection"], "no further document is tried"
    assert await texts(store) == {"w:new", "x:old", "y:old", "z:old"}
    await store.upsert(batch)
    assert await texts(store) == {f"{name}:new" for name in names}


# ----------------------------------------------------------------------------------------


async def test_acl_and_delete_survive_cancellation_and_reach_hidden_chunks(
    backend: Backend,
) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", OLD))
    backend.client.before["delete_payload"] = down
    with pytest.raises(RetrievalError):
        await store.upsert(version("doc", NEW))
    backend.client.before.clear()

    async def slow(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.2)

    backend.client.before["set_payload"] = slow
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await store.update_document_acl("acme", "doc", ["board"])
    backend.client.before.clear()
    assert await store.delete_document("acme", "doc") > 0
    assert await store.count() == 0


async def test_interrupted_writes_are_listed_and_finished_from_another_process(
    backend: Backend,
) -> None:
    store, operator = await backend.retriever(), await backend.retriever()
    for name in ("complete", "partial", "kept"):
        await store.upsert(version(name, ["old"]))
    await store.upsert(version("fine", ["a"]))
    assert await operator.interrupted_writes() == []

    backend.client.before["delete_payload"] = crash
    with pytest.raises(SystemError):
        await store.upsert(version("complete", ["new1", "new2"]))
    del backend.client.before["delete_payload"]

    calls = 0

    async def crash_on_shared(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise SystemError("process died")

    backend.client.before["upsert"] = crash_on_shared
    with pytest.raises(SystemError):  # dies after hiding "old", before rewriting it
        await store.upsert(version("partial", ["old", "new"]))
    calls = 0
    with pytest.raises(SystemError):  # dies while the previous version is still served
        await store.upsert(version("kept", ["new1", "new2", "new3"]))
    backend.client.before.clear()

    found = {w.document_id: (w.complete, w.served) for w in await operator.interrupted_writes()}
    assert found == {"complete": (True, False), "partial": (False, False), "kept": (False, True)}
    assert await texts(store) == {"fine:a", "kept:old"}

    left = await operator.finish_interrupted_writes()
    assert [(w.tenant_id, w.document_id) for w in left] == [("acme", "partial")]
    # The API that is still running serves the result without a restart.
    assert await texts(store) == {"fine:a", "kept:old", "complete:new1", "complete:new2"}
    await store.upsert(version("partial", ["old", "new"]))
    assert await operator.interrupted_writes() == []
    assert {"partial:old", "partial:new"} <= await texts(store)


async def test_same_document_id_in_two_tenants_is_independent(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", ["a"], tenant="acme"))
    await store.upsert(version("doc", ["b"], tenant="globex"))
    globex = Principal(subject="g", tenant_id="globex")
    backend.client.before["delete_payload"] = down
    with pytest.raises(RetrievalError):
        await store.upsert(version("doc", ["a", "c"], tenant="acme"))
    backend.client.before.clear()
    assert await texts(store) == set()
    assert await texts(store, globex) == {"doc:b"}


async def test_first_upload_cancelled_while_provisioning_leaves_a_complete_collection(
    backend: Backend,
) -> None:
    store = await backend.retriever()

    async def slow(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.1)

    backend.client.before["create_payload_index"] = slow
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.15):
            await store.upsert(version("doc", ["a"]))
    await store.upsert(version("doc", ["a"]))
    assert await texts(store) == {"doc:a"}
    info = await backend.client.real.get_collection(backend.collection)
    if info.payload_schema:  # the in-memory client reports no indexes
        assert set(info.payload_schema) == set(module.PAYLOAD_INDEXES)


async def test_missing_payload_indexes_are_repaired_by_the_write_path_only(
    backend: Backend,
) -> None:
    store = await backend.retriever()
    await store.bootstrap()
    real = backend.client.real
    if not (await real.get_collection(backend.collection)).payload_schema:
        pytest.skip("the in-memory client has no payload indexes")
    await real.delete_payload_index(backend.collection, "published_day")
    backend.client.calls.clear()
    assert await store.ready()
    assert set(backend.client.calls) == {"get_collection"}
    await store.bootstrap()
    schema = (await real.get_collection(backend.collection)).payload_schema
    assert set(schema) == set(module.PAYLOAD_INDEXES)


async def test_writes_through_a_serving_alias(backend: Backend) -> None:
    """Promoted corpora are served through an alias, and API uploads use the same name."""
    store = await backend.retriever()
    await store.upsert(version("doc", OLD))
    alias = f"{backend.collection}-alias"
    await backend.client.real.update_collection_aliases(
        change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=backend.collection, alias_name=alias
                )
            )
        ]
    )
    served = await backend.retriever(qdrant_collection=alias)
    await served.upsert(version("doc", NEW))
    assert await texts(store) == {f"doc:{word}" for word in NEW}
    assert await served.update_document_acl("acme", "doc", ["board"]) == len(NEW)
    assert await served.finish_interrupted_writes() == []
    assert await served.delete_document("acme", "doc") == len(NEW)


async def test_reads_and_writes_work_when_unindexed_filters_are_forbidden(
    backend: Backend,
) -> None:
    """Qdrant Cloud enables this strict mode by default."""
    store = await backend.retriever()
    await store.bootstrap()
    real = backend.client.real
    if (await real.get_collection(backend.collection)).payload_schema:
        await real.update_collection(
            backend.collection,
            strict_mode_config=models.StrictModeConfig(
                enabled=True, unindexed_filtering_retrieve=False, unindexed_filtering_update=False
            ),
        )
    await store.upsert(version("doc", OLD))
    await store.upsert(version("doc", NEW))
    assert await store.update_document_acl("acme", "doc", []) == len(NEW)
    assert await store.interrupted_writes() == []
    query = QueryRequest(question="revenue", top_k=10, as_of=date(2024, 6, 1))
    hits = await store.search(query, READER.model_copy(update={"groups": ["finance"]}))
    assert {hit.chunk.content_hash for hit in hits} == set(NEW)
    assert await store.delete_document("acme", "doc") == len(NEW)


async def test_point_without_an_acl_is_never_returned(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("open", ["a"]))
    await store.upsert(version("damaged", ["b"], allowed_groups=["board"]))
    await backend.client.real.delete_payload(
        backend.collection,
        keys=["allowed_groups"],
        points=models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value="damaged"))
            ]
        ),
        wait=True,
    )
    with capture_logs() as logs:
        assert await texts(store) == {"open:a"}
    assert [log["reasons"] for log in logs] == [{"missing_acl": 1}]
    assert store.collectors()[0].labels("missing_acl")._value.get() == 1


async def test_release_script_reports_then_finishes(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import release_qdrant_write_lease as script

    store = await backend.retriever()
    await store.upsert(version("doc", OLD))
    await store.upsert(version("lost", ["old", "x"]))
    backend.client.before["delete_payload"] = crash
    with pytest.raises(SystemError):
        await store.upsert(version("doc", NEW))
    del backend.client.before["delete_payload"]
    backend.client.after["set_payload"] = crash
    with pytest.raises(SystemError):
        await store.upsert(version("lost", ["old", "y"]))
    backend.client.after.clear()

    operator = await backend.retriever()
    monkeypatch.setattr(script, "QdrantRetriever", lambda settings: operator)
    monkeypatch.setattr(script, "get_settings", lambda: operator._settings)
    assert await script.release(confirmed=False) == 1
    assert await texts(store) == set(), "a report changes nothing"
    assert await script.release(confirmed=True) == 1
    assert await texts(store) == {f"doc:{word}" for word in NEW}
    report = capsys.readouterr().out
    assert "document 'lost'" in report and "send" in report
    await store.upsert(version("lost", ["old", "y"]))
    assert await script.release(confirmed=True) == 0


async def test_search_checks_the_collection_while_it_embeds(backend: Backend) -> None:
    store = await backend.retriever()
    await store.upsert(version("doc", ["a"]))
    await texts(store)

    both = asyncio.Barrier(2)

    async def meet(*args: Any, **kwargs: Any) -> None:
        await both.wait()  # passes only while the other call is also in flight

    backend.embedding = meet
    backend.client.before["get_collection"] = meet
    assert await texts(store) == {"doc:a"}
    backend.embedding = None
    backend.client.before.clear()

    # The check still gates the answer: an index swapped underneath is refused.
    foreign = await backend.retriever(embedding_model="another-model")
    backend.client.calls.clear()
    with pytest.raises(RetrievalError, match="embedding_model"):
        await texts(foreign)
    assert "query_points" not in backend.client.calls
