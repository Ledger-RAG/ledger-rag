"""Remote dense/BM25 hybrid retrieval, isolated by tenant and ACL.

Sparse TF uses BM25 k1=1.2, b=0.75 and a fixed reference length of 256
tokens; Qdrant supplies corpus IDF. No local embedding model is loaded.
Upsert receives full document chunk sets.

**Replacing a document** never exposes a mixture of versions and never affects any
other document. Unfinished chunks carry ``pending_write`` in their payload, and every
search filters those out on the server:

1. chunks whose ids are new are stored hidden, while the old version is still served;
2. the old version is hidden, and chunks whose ids both versions share are rewritten;
3. once every chunk is found in place, the marker is cleared, which publishes the new
   version, and the published chunks are counted;
4. the old version's leftovers, still hidden, are deleted.

A write that fails or whose process dies therefore leaves the old version served
(step 1) or that one document hidden (steps 2-3), in every instance and across
restarts. Sending the same upload again repairs it, because chunk ids are
deterministic; ``finish_interrupted_writes()`` publishes a version that was stored
completely. The documents of a batch are replaced one after another, and a conflict or
failure on one leaves the others alone.

**An upload replaces the document it found when it started.** Embedding can take minutes
and happens before a write takes its turn. If the document's ACL was changed, or it was
deleted or uploaded again in the meantime, the upload fails with ``write_conflict`` and
writes nothing. Within an instance this always holds, even for a document that did not
exist yet: a deletion (or ACL change) that found nothing still wins over a first upload
that is running. Changes made by other processes are recognized in the stored chunks,
whose ``write_id`` names the upload or ACL change that wrote them last. They are looked
for before step 1, before step 2 and before publishing in step 3. This is not a
distributed lock. Another process's change goes unnoticed, and is overwritten, only if

- it deletes (or restricts) a document that is not stored yet; or
- the new version has exactly the stored chunk ids (the same text sent again) and the
  change lands between the check before step 2 and the first rewritten chunk.

Within an instance writes run one at a time and searches never wait for them. A write
that has started finishes even if the request that asked for it is cancelled, and each
idempotent operation is repeated over short Qdrant outages.

Readiness is read-only: it validates reachability and schema/identity and never
creates or alters a collection. Provisioning (collection, sparse IDF modifier,
metadata and missing payload indexes) happens only on explicit paths: ``bootstrap()``
(``LEDGER_QDRANT_BOOTSTRAP_ON_STARTUP``), document upsert/ingestion, or
``create_empty_collection()`` for staged builds.
"""

import asyncio
import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Container,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, TypeVar, cast
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx
import structlog
from prometheus_client import Counter as PrometheusCounter
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Chunk, Hit, Principal, QueryRequest
from ledger_rag.core.retry import (
    RETRYABLE_STATUS,
    RetryPolicy,
    call_with_retries,
    send_with_retries,
)
from ledger_rag.generation.providers import _endpoint
from ledger_rag.ingestion.chunking import contextual_text
from ledger_rag.retrieval import ann

T = TypeVar("T")
DocumentKey = tuple[str, str]  # tenant id, document id
StoredDocument = dict[str, dict[str, Any]]  # point id -> the STATE_KEYS of its payload
Reason = Literal[
    "retrieval_failed",
    "index_unavailable",
    "index_missing",
    "index_rejected",
    "index_incompatible",
    "embedding_unavailable",
    "embedding_rejected",
    "embedding_invalid",
    "write_conflict",
]


class RetrievalError(RuntimeError):
    """A retrieval transport, embedding or collection compatibility failure.

    The message is written for the operator's log: it names settings and never contains
    document text, queries or credentials. ``reason`` is a stable code for clients.
    ``documents`` are those an upload did not replace; the message names them only by the
    hash that other log lines use.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: Reason = "retrieval_failed",
        documents: tuple[DocumentKey, ...] = (),
    ) -> None:
        super().__init__(message)
        self.reason: Reason = reason
        self.documents = documents


@dataclass(frozen=True)
class InterruptedWrite:
    """A document with hidden chunks: its upload failed, or is running right now."""

    tenant_id: str
    document_id: str
    # Every chunk of the new version is stored; only its publication is missing.
    complete: bool
    # An earlier complete version of the document is still searchable.
    served: bool


@dataclass(eq=False)
class _Upload:
    """A running upload: its documents as it found them, and those changed here since."""

    found: dict[DocumentKey, StoredDocument] = field(default_factory=dict)
    overtaken: set[DocumentKey] = field(default_factory=set)


# Payload key of a chunk that is not published: ``<write id>:<chunks in this version>``,
# or ``<write id>:0`` on the version being replaced.
PENDING_KEY = "pending_write"
# Payload key naming the upload or ACL change that wrote a chunk last. It stays after
# publication, so that a change back to the same text and ACL is still seen as a change.
WRITE_KEY = "write_id"
# What tells whether a stored document was changed.
STATE_KEYS = ["allowed_groups", PENDING_KEY, WRITE_KEY]
HEAD_KEYS = ["document_id", "title", "published_at", "allowed_groups", "metadata"]
PUBLISHED = models.IsEmptyCondition(is_empty=models.PayloadField(key=PENDING_KEY))
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType | models.KeywordIndexParams] = {
    "tenant_id": ann.tenant_index_schema(),
    "document_id": models.PayloadSchemaType.KEYWORD,
    "allowed_groups": models.PayloadSchemaType.KEYWORD,
    "published_day": models.PayloadSchemaType.INTEGER,
    PENDING_KEY: models.PayloadSchemaType.KEYWORD,
}
# How long one idempotent write operation is repeated while Qdrant is unavailable.
WRITE_RETRY_SECONDS = 30.0
# Chunks ``document_heads`` reads at most; beyond it the result is partial and logged.
MAX_SCANNED_CHUNKS = 200_000
# Corpus build status and lineage (ledger_rag.corpus), kept beside the index it describes.
BUILD_RECORD_KEY = "ledger_build"
# ``chunk_index`` reports this single group for a document whose chunks disagree on
# ``allowed_groups``; it never equals a real ACL, so a diff flags the document.
INCONSISTENT_ACL = "\x00inconsistent-acl"
logger = structlog.get_logger(__name__)


def _sparse(text: str, *, document: bool) -> models.SparseVector:
    tokens = re.findall(r"\w+", text.lower())
    counts = Counter(tokens)
    weights: dict[int, float] = defaultdict(float)
    for term, frequency in counts.items():
        index = int.from_bytes(hashlib.blake2s(term.encode(), digest_size=4).digest(), "big")
        weight = (
            frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * len(tokens) / 256))
            if document
            else 1.0
        )
        weights[index] += weight
    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[weights[index] for index in indices])


# Text formula each chunk profile embeds; v1 keeps its original identity value.
CHUNK_TEXT = {"v1": "title-header-v1", "v2": "contextual-v2", "v3": "contextual-v3"}


def same_model(served: str, configured: str) -> bool:
    """Whether two spellings name one model: only the last path component counts."""

    def short(name: str) -> str:
        return name.rstrip("/").rpartition("/")[2].lower()

    return short(served) == short(configured)


def _log_id(document: DocumentKey) -> str:
    """Correlates with the API's log lines, which do not contain document ids either."""
    return hashlib.sha256(document[1].encode()).hexdigest()[:12]


def _failure(failed: Mapping[DocumentKey, RetrievalError], total: int) -> RetrievalError:
    """One error for the documents of a batch that could not be written."""
    messages: dict[str, list[str]] = defaultdict(list)
    for document, exc in failed.items():
        messages[str(exc)].append(_log_id(document))
    details = "; ".join(f"{', '.join(ids)}: {message}" for message, ids in messages.items())
    # Sending the upload again settles a conflict; any other failure needs attention first.
    others = [exc.reason for exc in failed.values() if exc.reason != "write_conflict"]
    return RetrievalError(
        f"{len(failed)} of {total} documents were not written ({details})",
        reason=others[0] if others else "write_conflict",
        documents=tuple(failed),
    )


def _describe_profile(profile: object, summary_version: object) -> str:
    return f"{profile} (summaries {summary_version})" if summary_version else str(profile)


async def _both(first: Coroutine[Any, Any, object], second: Coroutine[Any, Any, T]) -> T:
    """Run two calls at once and return the second; a failure cancels the other one."""
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(first)
            result = group.create_task(second)
    except BaseExceptionGroup as errors:
        raise errors.exceptions[0] from None
    return result.result()


def _connection_limits(url: str) -> httpx.Limits:
    """Reuse connections only where opening one is expensive (TLS).

    On a reused connection Qdrant holds back the end of a reply until the client has
    acknowledged the start, which took 45 ms per search measured between two containers; a new
    plain connection took under 1 ms. qdrant-client makes this exception for localhost only.
    """
    reuse = 0 if urlsplit(url).scheme == "http" else 20
    return httpx.Limits(max_connections=100, max_keepalive_connections=reuse)


class QdrantRetriever:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._retry = RetryPolicy.from_settings(settings)
        self._collection = settings.qdrant_collection
        self._client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            timeout=math.ceil(min(settings.query_deadline_seconds, 120)),
            limits=_connection_limits(settings.qdrant_url),
        )
        self._embedding_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=5),
            follow_redirects=False,
        )
        self._write_lock = asyncio.Lock()
        self._writes: set[asyncio.Task[Any]] = set()
        self._uploads: set[_Upload] = set()
        # Whether the last search found a compatible collection; see ``_query_vector``.
        self._validated = False
        self._not_ready = ""
        self._truncate_embeddings = False
        self._accepted_models: set[str] = set()
        self._staging_collection = False
        self._rejected_points = PrometheusCounter(
            "ledger_qdrant_rejected_points",
            "Retrieved Qdrant points dropped as corrupt or filter-violating",
            ["reason"],
            registry=None,
        )
        self._ann_profile: ann.AnnProfile | None = None
        self._ann_params: models.VectorParams | None = None
        # What the stored vectors mean. The server's address is deliberately absent: it moves
        # between hosts and containers without changing a vector.
        self._identity: dict[str, str | int | float] = {
            "ledger_schema": 2,
            "chunk_text": CHUNK_TEXT[settings.chunk_profile],
            "embedding_model": settings.embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "sparse_model": "hashed-bm25-k1=1.2-b=0.75-avgdl=256-blake2s32-v1",
        }
        if settings.embedding_space_id:
            self._identity["ledger_schema"] = 3
            self._identity["embedding_space_id"] = settings.embedding_space_id
        if settings.chunk_profile != "v1":
            # v1 collections predate these keys, so their absence means v1.
            self._identity["chunk_profile"] = settings.chunk_profile
        if settings.chunk_summary_version:
            self._identity["chunk_summary_version"] = settings.chunk_summary_version
        if settings.qdrant_ann_strategy != "legacy":
            # Index settings are part of the identity: switching strategy needs an explicit
            # migration, and readiness only compares, it never rewrites.
            self._ann_profile = ann.get_profile(settings.qdrant_ann_strategy)
            self._ann_params = ann.vector_params(
                self._ann_profile,
                settings.embedding_dimensions,
                tenant_partitioned=settings.qdrant_tenant_partitioned,
                disable_global_graph=settings.qdrant_disable_global_graph,
            )
            self._identity.update(
                ann.ann_identity(
                    self._ann_profile,
                    settings.embedding_dimensions,
                    tenant_partitioned=settings.qdrant_tenant_partitioned,
                    disable_global_graph=settings.qdrant_disable_global_graph,
                )
            )

    def _dense_vector_params(self) -> models.VectorParams:
        if self._ann_params is not None:
            return self._ann_params
        return models.VectorParams(
            size=self._settings.embedding_dimensions,
            distance=models.Distance.COSINE,
            on_disk=True if self._settings.qdrant_quantization != "none" else None,
        )

    # --- Qdrant calls ---------------------------------------------------------------

    @contextmanager
    def _qdrant_errors(self) -> Iterator[None]:
        """Turn client exceptions, whose text can quote stored payloads, into RetrievalError."""
        try:
            yield
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                raise RetrievalError(
                    f"Qdrant collection {self._collection!r} does not exist; ingest a document, "
                    "set LEDGER_QDRANT_BOOTSTRAP_ON_STARTUP=true or point "
                    "LEDGER_QDRANT_COLLECTION at an existing collection",
                    reason="index_missing",
                ) from None
            raise RetrievalError(
                f"Qdrant returned HTTP {exc.status_code}",
                reason=(
                    "index_unavailable" if exc.status_code in RETRYABLE_STATUS else "index_rejected"
                ),
            ) from None
        except ResourceExhaustedResponse:
            raise RetrievalError(
                "Qdrant is rate limiting requests", reason="index_unavailable"
            ) from None
        except ResponseHandlingException as exc:
            raise RetrievalError(
                f"Qdrant is unreachable ({type(exc.source).__name__})", reason="index_unavailable"
            ) from None

    async def _persist(self, operation: Callable[[], Awaitable[T]]) -> T:
        """Run one idempotent operation of a write, repeating it while Qdrant is unavailable."""
        started, attempt = time.monotonic(), 0
        while True:
            try:
                with self._qdrant_errors():
                    return await operation()
            except RetrievalError as exc:
                delay = min(self._retry.max_delay, self._retry.base_delay * 2**attempt)
                elapsed = time.monotonic() - started
                if exc.reason != "index_unavailable" or elapsed + delay > WRITE_RETRY_SECONDS:
                    raise
            attempt += 1
            logger.info("qdrant_write_retry", attempt=attempt, delay_ms=round(delay * 1000))
            await asyncio.sleep(delay)

    async def _exclusive(self, work: Callable[[], Awaitable[T]], *, operation: str) -> T:
        """Run one write at a time, to its end even if the caller is cancelled.

        A cancelled caller has not lost anything: the write either completes, or leaves
        only its own document hidden until the upload is sent again.
        """
        await self._write_lock.acquire()

        async def run() -> T:
            try:
                return await work()
            except Exception as exc:
                logger.error(
                    "qdrant_write_failed",
                    operation=operation,
                    error_class=type(exc).__name__,
                    reason=getattr(exc, "reason", None),
                    detail=str(exc) if isinstance(exc, RetrievalError) else None,
                )
                raise
            finally:
                self._write_lock.release()

        task = asyncio.create_task(run())
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)
        try:
            await asyncio.wait({task})  # does not cancel the task it waits for
        except asyncio.CancelledError:
            logger.warning("qdrant_write_detached", operation=operation)
            task.add_done_callback(
                lambda done: logger.info(
                    "qdrant_write_settled",
                    operation=operation,
                    succeeded=not done.cancelled() and done.exception() is None,
                )
            )
            raise
        return task.result()

    # --- Provisioning ---------------------------------------------------------------

    async def _create_collection(self) -> None:
        created = await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={"dense": self._dense_vector_params()},
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            quantization_config=self._quantization(),
            metadata=self._identity,
        )
        if not created:
            raise RetrievalError("Qdrant did not acknowledge collection creation")

    async def create_empty_collection(self) -> None:
        """Claim a new staging collection; never reuse an existing or partial index."""

        async def work() -> None:
            if await self._client.collection_exists(self._collection):
                raise RetrievalError("Destination collection already exists; use a new name")
            await self._create_collection()
            await self._ensure_collection(create=False)
            await self._create_payload_indexes()
            self._staging_collection = True

        await self._exclusive(work, operation="create_collection")

    async def _create_payload_indexes(self, present: Container[str] = ()) -> None:
        for name, schema in PAYLOAD_INDEXES.items():
            if name not in present:
                await self._client.create_payload_index(
                    self._collection, field_name=name, field_schema=schema, wait=True
                )

    # --- Corpus builds: lineage record, readback and document administration -------

    async def set_build_record(self, record: Mapping[str, Any]) -> None:
        """Store the build's status and lineage in the collection metadata."""

        async def work() -> None:
            await self._client.update_collection(
                self._collection, metadata={BUILD_RECORD_KEY: dict(record)}
            )

        await self._exclusive(work, operation="build_record")

    async def build_record(self) -> dict[str, Any] | None:
        info = await self._client.get_collection(self._collection)
        record = (info.config.metadata or {}).get(BUILD_RECORD_KEY)
        return record if isinstance(record, dict) else None

    async def sample_points(self, limit: int) -> list[tuple[dict[str, Any], list[float] | None]]:
        """Stored payloads and dense vectors for readback validation (ordered by point id)."""
        points, _ = await self._client.scroll(
            self._collection, limit=limit, with_payload=True, with_vectors=["dense"]
        )
        sample = []
        for point in points:
            vectors = point.vector if isinstance(point.vector, dict) else {}
            dense = vectors.get("dense")
            vector = (
                [float(value) for value in dense if isinstance(value, (int, float))]
                if isinstance(dense, list)
                else None
            )
            sample.append((dict(point.payload or {}), vector))
        return sample

    @staticmethod
    def _document_filter(tenant_id: str, document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=document_id)
                ),
            ]
        )

    async def count_document(self, tenant_id: str, document_id: str) -> int:
        result = await self._client.count(
            self._collection,
            count_filter=self._document_filter(tenant_id, document_id),
            exact=True,
        )
        return int(result.count)

    async def update_document_acl(
        self, tenant_id: str, document_id: str, allowed_groups: list[str]
    ) -> int:
        """Replace a document's ACL on every chunk without re-embedding; returns chunks changed."""
        document = self._document_filter(tenant_id, document_id)

        async def work() -> int:
            await self._ensure_collection(create=False)
            found = await self._persist(lambda: self.count_document(tenant_id, document_id))
            self._overtake((tenant_id, document_id))
            write_id = uuid4().hex
            if found:
                # Another process may be uploading this document with the ACL being replaced.
                # Taking over its hidden chunks makes that upload fail instead of publishing.
                await self._persist(
                    lambda: self._client.set_payload(
                        self._collection,
                        payload={PENDING_KEY: f"{write_id}:0"},
                        points=models.Filter(must=[document], must_not=[PUBLISHED]),
                        wait=True,
                    )
                )
                await self._persist(
                    lambda: self._client.set_payload(
                        self._collection,
                        payload={"allowed_groups": list(allowed_groups), WRITE_KEY: write_id},
                        points=document,
                        wait=True,
                    )
                )
            return found

        return await self._exclusive(work, operation="update_acl")

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        """Remove every chunk of one tenant's document; returns chunks deleted."""

        async def work() -> int:
            await self._ensure_collection(create=False)
            found = await self._persist(lambda: self.count_document(tenant_id, document_id))
            # Even when nothing was found: a first upload that is still running must not
            # bring the document back after its deletion.
            self._overtake((tenant_id, document_id))
            if found:
                await self._delete(self._document_filter(tenant_id, document_id))
            return found

        return await self._exclusive(work, operation="delete_document")

    async def bootstrap(self) -> None:
        """Explicitly provision a missing collection or payload index, then validate it.

        Nothing else about an existing collection is altered.
        """
        await self._exclusive(lambda: self._ensure_collection(create=True), operation="bootstrap")

    async def count(self) -> int:
        await self._ensure_collection(create=False)
        return (await self._client.count(self._collection, exact=True)).count

    def _check_chunk_identity(self, metadata: dict[str, object]) -> None:
        stored = (
            metadata.get("chunk_profile", "v1"),
            metadata.get("chunk_summary_version", ""),
        )
        configured = (self._settings.chunk_profile, self._settings.chunk_summary_version)
        if stored != configured:
            raise RetrievalError(
                f"Qdrant collection {self._collection!r} was built with chunk profile "
                f"{_describe_profile(*stored)} but the service is configured for "
                f"{_describe_profile(*configured)}; set LEDGER_CHUNK_PROFILE and "
                "LEDGER_CHUNK_SUMMARY_VERSION to match the collection or point "
                "LEDGER_QDRANT_COLLECTION at a matching collection",
                reason="index_incompatible",
            )

    async def _ensure_collection(self, *, create: bool) -> None:
        """Validate the collection; ``create`` is only legal inside ``_exclusive``."""
        with self._qdrant_errors():
            await self._validate_collection(create=create)

    async def _compatible(self) -> None:
        await self._ensure_collection(create=False)

    async def _validate_collection(self, *, create: bool) -> None:
        created = False
        if create and not await self._client.collection_exists(self._collection):
            try:
                await self._create_collection()
                created = True
            except Exception:
                # Another process may have provisioned it concurrently; validate theirs.
                if not await self._client.collection_exists(self._collection):
                    raise
        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        sparse = info.config.params.sparse_vectors
        metadata = info.config.metadata or {}
        self._check_chunk_identity(metadata)
        problems = [
            f"{key} is {metadata.get(key)!r} in the collection but {self._identity.get(key)!r} "
            "in the service"
            for key in sorted({*self._identity, "embedding_space_id"})
            if metadata.get(key) != self._identity.get(key)
        ]
        if not isinstance(vectors, dict) or "dense" not in vectors:
            problems.append("the 'dense' vector is missing")
        elif vectors["dense"].size != self._settings.embedding_dimensions:
            problems.append(
                f"vectors have {vectors['dense'].size} dimensions but "
                f"LEDGER_EMBEDDING_DIMENSIONS is {self._settings.embedding_dimensions}"
            )
        elif vectors["dense"].distance != models.Distance.COSINE:
            problems.append("the vector distance is not cosine")
        if not sparse or "sparse" not in sparse or sparse["sparse"].modifier != models.Modifier.IDF:
            problems.append("the 'sparse' vector with the IDF modifier is missing")
        # Legacy mode must not silently serve an ANN-provisioned collection.
        if self._ann_profile is None and ann.is_ann_metadata(metadata):
            problems.append("it was built with an ANN strategy (LEDGER_QDRANT_ANN_STRATEGY)")
        if problems or not isinstance(vectors, dict):
            raise RetrievalError(
                f"Qdrant collection {self._collection!r} embedding/schema identity is "
                f"incompatible: {'; '.join(problems)}",
                reason="index_incompatible",
            )
        if self._ann_params is not None:
            drift = ann.diff_vector_params(self._ann_params, vectors["dense"])
            if drift:
                raise RetrievalError(
                    f"Qdrant ANN configuration differs ({', '.join(drift)}); "
                    "provision or migrate the collection explicitly",
                    reason="index_incompatible",
                )
        elif self._settings.qdrant_quantization != "none":
            quantization = vectors["dense"].quantization_config
            if quantization is None:
                quantization = info.config.quantization_config
            if quantization != self._quantization():
                raise RetrievalError(
                    "Qdrant quantization configuration is incompatible; "
                    "provision or migrate the collection explicitly",
                    reason="index_incompatible",
                )
        if create:
            # Also repairs a collection whose provisioning was interrupted.
            await self._create_payload_indexes(() if created else (info.payload_schema or ()))

    def _quantization(self) -> models.QuantizationConfig | None:
        return ann.quantization_config(self._settings.qdrant_quantization)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        size = self._settings.embedding_batch_size
        # The first batch shows whether the server shortens its vectors; see ``_embed_batch``.
        first = await self._embed_batch(texts[:size])
        limit = asyncio.Semaphore(self._settings.embedding_concurrency)

        async def embed(start: int) -> list[list[float]]:
            async with limit:
                return await self._embed_batch(texts[start : start + size])

        try:
            async with asyncio.TaskGroup() as group:
                rest = [group.create_task(embed(start)) for start in range(size, len(texts), size)]
        except BaseExceptionGroup as errors:
            raise errors.exceptions[0] from None
        return first + [vector for batch in rest for vector in batch.result()]

    async def probe_embeddings(self) -> int:
        """Embed a fixed word through the configured endpoint; the vector size."""
        return len((await self._embed(["ledger"]))[0])

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Vectors of exactly the configured size.

        ``dimensions`` asks the server to shorten Matryoshka vectors, and servers refuse it
        for other models even at the native size, so it is sent only once the server has
        shown that its vectors are longer than configured.
        """
        expected = self._settings.embedding_dimensions
        shortened = self._truncate_embeddings
        vectors = await self._request_embeddings(texts, shorten=shortened)
        native = len(vectors[0])
        if native > expected and not shortened:
            try:
                vectors = await self._request_embeddings(texts, shorten=True)
            except RetrievalError as exc:
                if exc.reason != "embedding_rejected":
                    raise
                raise RetrievalError(
                    f"{exc}: the embedding model returns {native} dimensions and refuses to "
                    f"shorten them to {expected}; set LEDGER_EMBEDDING_DIMENSIONS={native} "
                    "(existing collections must be rebuilt)",
                    reason="embedding_rejected",
                ) from None
        if len(vectors[0]) != expected:
            raise RetrievalError(
                f"Invalid embedding response: expected {expected} dimensions "
                f"(LEDGER_EMBEDDING_DIMENSIONS), got {len(vectors[0])}",
                reason="embedding_invalid",
            )
        self._truncate_embeddings = shortened or native > expected
        return vectors

    async def _request_embeddings(self, texts: list[str], *, shorten: bool) -> list[list[float]]:
        """One request; the returned vectors are finite, non-zero and equally long."""
        body: dict[str, Any] = {"model": self._settings.embedding_model, "input": texts}
        if shorten:
            body["dimensions"] = self._settings.embedding_dimensions
        key = self._settings.embedding_api_key
        try:
            request = self._embedding_client.build_request(
                "POST",
                _endpoint(self._settings.embedding_base_url, "embeddings"),
                headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else {},
                json=body,
            )
            response = await send_with_retries(
                lambda: self._embedding_client.send(request), self._retry, operation="embedding"
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise RetrievalError(
                f"Embedding endpoint returned HTTP {status}",
                reason=(
                    "embedding_unavailable" if status in RETRYABLE_STATUS else "embedding_rejected"
                ),
            ) from None
        except httpx.HTTPError:
            raise RetrievalError(
                "Embedding endpoint transport failure", reason="embedding_unavailable"
            ) from None
        try:
            data = response.json()
            self._check_served_model(data.get("model"))
            rows = data["data"]
            if not isinstance(rows, list) or len(rows) != len(texts):
                raise ValueError(f"expected {len(texts)} rows")
            vectors: dict[int, list[float]] = {}
            for row in rows:
                index, vector = row["index"], row["embedding"]
                if type(index) is not int or index not in range(len(texts)) or index in vectors:
                    raise ValueError("row indexes do not match the inputs")
                if (
                    not isinstance(vector, list)
                    or any(
                        type(value) not in {int, float} or not math.isfinite(value)
                        for value in vector
                    )
                    or not any(vector)
                ):
                    raise ValueError("a vector is empty, zero or not finite numbers")
                vectors[index] = [float(value) for value in vector]
            if len({len(vector) for vector in vectors.values()}) != 1:
                raise ValueError("vectors differ in length")
            return [vectors[index] for index in range(len(texts))]
        except (ValueError, OverflowError) as exc:
            # JSONDecodeError quotes a position, never content; the other texts are above.
            raise RetrievalError(
                f"Invalid embedding response: {exc}", reason="embedding_invalid"
            ) from None
        except (TypeError, KeyError, AttributeError):
            raise RetrievalError(
                "Invalid embedding response: not an OpenAI-compatible embeddings object",
                reason="embedding_invalid",
            ) from None

    def _check_served_model(self, served: object) -> None:
        """Refuse vectors of another model, but not another spelling of the same one.

        Servers report a repository id, a local path or a bare name for one model, so only
        the last path component counts. A gateway alias cannot be recognized; declaring
        ``LEDGER_EMBEDDING_SPACE_ID`` takes over responsibility for what is served.
        """
        configured = self._settings.embedding_model
        if not served or served in self._accepted_models:
            return
        if not isinstance(served, str):
            raise ValueError("the model name is not a string")

        if not same_model(served, configured):
            if not self._settings.embedding_space_id:
                raise RetrievalError(
                    f"Embedding server serves model {served[:200]!r} but LEDGER_EMBEDDING_MODEL "
                    f"is {configured!r}; set it to the served model, or set "
                    "LEDGER_EMBEDDING_SPACE_ID to declare the vector space yourself",
                    reason="embedding_invalid",
                )
            logger.warning(
                "embedding_model_name_differs", configured=configured, served=served[:200]
            )
        self._accepted_models.add(served)

    async def upsert(self, chunks: list[Chunk]) -> None:
        """Replace the documents these chunks belong to; see the module docstring."""
        await self._upsert(chunks)

    async def append_staging(
        self, chunks: list[Chunk], *, dense: Mapping[str, list[float]] | None = None
    ) -> None:
        """Skip redundant stale deletes only for a collection claimed by this instance.

        ``dense`` supplies stored vectors (by chunk id, from ``read_dense``) so unchanged
        chunks of an incremental build are not embedded again; other chunks are embedded.
        """
        if not self._staging_collection:
            raise RetrievalError("Staging writes require a newly claimed collection")
        await self._upsert(chunks, replace_documents=False, reuse=dense)

    async def chunk_index(
        self, source: str, tenant_id: str
    ) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
        """``({document_id: {chunk_id: document_version}}, {document_id: groups})``.

        Payload-only scroll of one tenant in ``source`` used to diff an incremental
        build against its base; chunk text and vectors are not read.
        """
        selector = models.Filter(
            must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
        )
        index: dict[str, dict[str, str]] = {}
        acls: dict[str, list[str]] = {}
        disagreeing: set[str] = set()
        offset: Any = None
        while True:
            points, offset = await self._client.scroll(
                source,
                scroll_filter=selector,
                limit=1000,
                offset=offset,
                with_payload=[
                    "id",
                    "document_id",
                    "document_version",
                    "allowed_groups",
                    PENDING_KEY,
                ],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                if payload.get(PENDING_KEY):
                    continue  # an unfinished upload is not part of the base corpus
                chunk, document = payload.get("id"), payload.get("document_id")
                if isinstance(chunk, str) and isinstance(document, str):
                    version = payload.get("document_version")
                    index.setdefault(document, {})[chunk] = (
                        version if isinstance(version, str) else ""
                    )
                    groups = payload.get("allowed_groups")
                    current = (
                        [g for g in groups if isinstance(g, str)]
                        if isinstance(groups, list)
                        else []
                    )
                    if document not in acls:
                        acls[document] = current
                    elif sorted(acls[document]) != sorted(current):
                        disagreeing.add(document)
            if offset is None:
                for document in disagreeing:
                    acls[document] = [INCONSISTENT_ACL]
                return index, acls

    async def document_heads(
        self, tenant_id: str, groups: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        """One published chunk's metadata per document of a tenant, without its text.

        ``groups`` restricts the result to what a member of them may read; ``None`` is for
        the operator who writes the index.
        """
        selector = models.Filter(must=[*self._access(tenant_id, groups), PUBLISHED])
        heads: dict[str, dict[str, Any]] = {}
        offset: Any = None
        scanned = 0
        while True:
            with self._qdrant_errors():
                points, offset = await self._client.scroll(
                    self._collection,
                    scroll_filter=selector,
                    limit=1000,
                    offset=offset,
                    with_payload=HEAD_KEYS,
                    with_vectors=False,
                )
            for point in points:
                payload = point.payload or {}
                if not isinstance(payload.get("allowed_groups"), list):
                    continue  # Search refuses such a chunk, so its title is not shown either.
                if isinstance(document := payload.get("document_id"), str):
                    heads.setdefault(document, payload)
            scanned += len(points)
            if offset is None:
                break
            if scanned >= MAX_SCANNED_CHUNKS:
                logger.warning("document_heads_truncated", documents=len(heads))
                break
        return list(heads.values())

    async def read_dense(
        self, source: str, chunk_ids: Sequence[str], tenant_id: str
    ) -> dict[str, list[float]]:
        """Stored dense vectors of ``chunk_ids`` in collection ``source`` (incremental builds).

        The source must share this store's embedding identity and chunk profile, and
        every requested chunk must exist, belong to ``tenant_id`` and hold a finite
        vector of the configured dimensions; otherwise reuse would mix vector spaces
        or tenants, so it raises instead of falling back to partial data.
        """
        info = await self._client.get_collection(source)
        metadata = info.config.metadata or {}
        if any(metadata.get(key) != value for key, value in self._identity.items()):
            raise RetrievalError("Source collection has a different embedding identity")
        self._check_chunk_identity(metadata)
        if not chunk_ids:
            return {}
        points = await self._client.retrieve(
            source,
            ids=[str(uuid5(NAMESPACE_URL, chunk_id)) for chunk_id in chunk_ids],
            with_payload=["id", "tenant_id"],
            with_vectors=["dense"],
        )
        dimensions = self._settings.embedding_dimensions
        found: dict[str, list[float]] = {}
        for point in points:
            payload = point.payload or {}
            if payload.get("tenant_id") != tenant_id:
                raise RetrievalError("Source chunk belongs to a different tenant")
            vectors = point.vector if isinstance(point.vector, dict) else {}
            stored = vectors.get("dense")
            chunk_id = payload.get("id")
            if not isinstance(chunk_id, str) or not isinstance(stored, list):
                raise RetrievalError("Source collection has an unreadable dense vector")
            if len(stored) != dimensions or not all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
                for v in stored
            ):
                raise RetrievalError("Source collection has an invalid dense vector")
            found[chunk_id] = [float(v) for v in cast(list[float], stored)]
        if set(found) != set(chunk_ids):
            raise RetrievalError("Source collection is missing chunks selected for reuse")
        return found

    # --- Document writes --------------------------------------------------------------

    async def _upsert(
        self,
        chunks: list[Chunk],
        *,
        replace_documents: bool = True,
        reuse: Mapping[str, list[float]] | None = None,
    ) -> None:
        if not chunks:
            return
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise RetrievalError("Duplicate chunk IDs in upsert")
        documents = {(chunk.tenant_id, chunk.document_id) for chunk in chunks}
        upload = _Upload()
        self._uploads.add(upload)
        try:
            await self._exclusive(
                lambda: self._start(upload, documents if replace_documents else ()),
                operation="provision",
            )
            points = await self._prepare(chunks, reuse)
            if replace_documents:
                await self._exclusive(
                    lambda: self._replace(points, upload), operation="replace_documents"
                )
            else:
                # A staging collection is not served, and a failed build is never promoted.
                await self._exclusive(lambda: self._store(points), operation="append_staging")
        finally:
            self._uploads.discard(upload)

    async def _start(self, upload: _Upload, documents: Collection[DocumentKey]) -> None:
        """Provision the collection and record what ``upload`` is going to replace."""
        await self._ensure_collection(create=True)
        upload.found = {document: await self._stored(document) for document in documents}
        upload.overtaken.clear()  # what finished before this turn is part of ``found``

    async def _prepare(
        self, chunks: list[Chunk], reuse: Mapping[str, list[float]] | None
    ) -> list[models.PointStruct]:
        """Embed ``chunks``, except those whose vectors are in ``reuse``."""
        ids = [str(uuid5(NAMESPACE_URL, chunk.id)) for chunk in chunks]
        owners = {point_id: chunk for point_id, chunk in zip(ids, chunks, strict=True)}
        with self._qdrant_errors():
            existing = await self._client.retrieve(
                self._collection,
                ids=ids,
                with_payload=["tenant_id", "document_id"],
                with_vectors=False,
            )
        for point in existing:
            owner = owners[str(point.id)]
            if (
                not point.payload
                or point.payload.get("tenant_id") != owner.tenant_id
                or point.payload.get("document_id") != owner.document_id
            ):
                raise RetrievalError("Chunk ID is owned by a different tenant or document")
        if reuse is None:
            embeddings = await self._embed([contextual_text(chunk) for chunk in chunks])
        else:
            fresh = [chunk for chunk in chunks if chunk.id not in reuse]
            computed = iter(
                await self._embed([contextual_text(chunk) for chunk in fresh]) if fresh else []
            )
            embeddings = [reuse[c.id] if c.id in reuse else next(computed) for c in chunks]
        # Tokenizing a large document would otherwise stall concurrent requests.
        return await asyncio.to_thread(self._points, chunks, ids, embeddings)

    def _overtake(self, document: DocumentKey) -> None:
        """Make the uploads of ``document`` that are running in this instance conflict."""
        for upload in self._uploads:
            upload.overtaken.add(document)

    async def _stored(self, document: DocumentKey) -> StoredDocument:
        """The state of every chunk of ``document``, hidden ones included."""
        chunks: StoredDocument = {}
        offset: Any = None
        while True:
            points, offset = await self._persist(
                partial(
                    self._client.scroll,
                    self._collection,
                    scroll_filter=self._document_filter(*document),
                    limit=1000,
                    offset=offset,
                    with_payload=STATE_KEYS,
                    with_vectors=False,
                )
            )
            chunks.update({str(point.id): dict(point.payload or {}) for point in points})
            if offset is None:
                return chunks

    @staticmethod
    def _points(
        chunks: list[Chunk], ids: list[str], embeddings: list[list[float]]
    ) -> list[models.PointStruct]:
        points = []
        for chunk, point_id, dense in zip(chunks, ids, embeddings, strict=True):
            payload = chunk.model_dump(mode="json")
            payload["published_day"] = chunk.published_at.toordinal()
            points.append(
                models.PointStruct(
                    id=point_id,
                    payload=payload,
                    vector={
                        "dense": dense,
                        "sparse": _sparse(contextual_text(chunk), document=True),
                    },
                )
            )
        return points

    async def _store(self, points: Sequence[models.PointStruct]) -> None:
        size = self._settings.qdrant_upsert_batch_size
        for start in range(0, len(points), size):
            batch = list(points[start : start + size])
            await self._persist(
                partial(self._client.upsert, self._collection, points=batch, wait=True)
            )

    async def _each(
        self, documents: Sequence[DocumentKey], work: Callable[[DocumentKey], Awaitable[None]]
    ) -> dict[DocumentKey, RetrievalError]:
        """Run ``work`` for one document after another and return the failures.

        A failure does not stop the others, except while Qdrant is down: the rest are then
        left as they are instead of each waiting for it in vain.
        """
        failed: dict[DocumentKey, RetrievalError] = {}
        for position, document in enumerate(documents):
            try:
                await work(document)
            except RetrievalError as exc:
                failed[document] = exc
                if exc.reason == "index_unavailable" and not await self.ready():
                    return failed | dict.fromkeys(documents[position + 1 :], exc)
        return failed

    async def _replace(self, points: list[models.PointStruct], upload: _Upload) -> None:
        """Replace every document of ``points`` that ``upload`` still may replace."""
        documents: dict[DocumentKey, list[models.PointStruct]] = defaultdict(list)
        for point in points:
            payload = point.payload or {}
            documents[(payload["tenant_id"], payload["document_id"])].append(point)

        async def replace_document(document: DocumentKey) -> None:
            found = upload.found[document]
            if document in upload.overtaken or await self._stored(document) != found:
                raise RetrievalError(
                    "The document was uploaded again, deleted or given another ACL after this "
                    "upload started, and was left as it is. To replace it, send the upload again",
                    reason="write_conflict",
                )
            await self._write(document, documents[document], found)

        failed = await self._each(list(documents), replace_document)
        if failed:
            raise _failure(failed, len(documents))

    async def _write(
        self, document: DocumentKey, points: list[models.PointStruct], found: StoredDocument
    ) -> None:
        """Steps 1-4 of the module docstring for one document, now stored as ``found``."""
        write_id = uuid4().hex
        version: StoredDocument = {}
        for point in points:
            payload = point.payload = point.payload or {}
            payload.update({PENDING_KEY: f"{write_id}:{len(points)}", WRITE_KEY: write_id})
            version[str(point.id)] = {key: payload[key] for key in STATE_KEYS}
        await self._store([point for point in points if str(point.id) not in found])
        shared = [point for point in points if str(point.id) in found]
        await self._publish(document, write_id, version, found, shared)

    async def _publish(
        self,
        document: DocumentKey,
        write_id: str,
        version: StoredDocument,
        found: StoredDocument,
        shared: Sequence[models.PointStruct] = (),
    ) -> None:
        """Switch ``document`` from ``found`` to the hidden ``version`` (steps 2-4).

        Every chunk of ``version`` is stored, except that ``shared`` still has to be written
        over chunks of ``found`` with the same ids.
        """
        of_document = self._document_filter(*document)

        def marked(marker: str) -> models.FieldCondition:
            return models.FieldCondition(key=PENDING_KEY, match=models.MatchValue(value=marker))

        mine, replaced = marked(f"{write_id}:{len(version)}"), f"{write_id}:0"

        async def confirm(expected: StoredDocument) -> None:
            if await self._stored(document) != expected:
                # Withdrawn, so that ``finish_interrupted_writes`` cannot publish it either.
                await self._delete(models.Filter(must=[of_document, mine]))
                raise self._overlap()

        await confirm(version | found)
        if found:  # a first upload has nothing to hide
            await self._persist(
                lambda: self._client.set_payload(
                    self._collection,
                    payload={PENDING_KEY: replaced},
                    points=models.Filter(must=[of_document], must_not=[mine]),
                    wait=True,
                )
            )
            await self._store(shared)
            hidden = {point: {**state, PENDING_KEY: replaced} for point, state in found.items()}
            await confirm(hidden | version)
        await self._persist(
            lambda: self._client.delete_payload(
                self._collection,
                keys=[PENDING_KEY],
                points=models.Filter(must=[of_document, mine]),
                wait=True,
            )
        )
        self._overtake(document)
        # Another process may have hidden or deleted the chunks since they were confirmed.
        served = await self._persist(
            lambda: self._client.count(
                self._collection,
                count_filter=models.Filter(must=[of_document, PUBLISHED]),
                exact=True,
            )
        )
        if served.count != len(version):
            raise self._overlap()
        if found:
            await self._delete(models.Filter(must=[of_document, marked(replaced)]))

    @staticmethod
    def _overlap() -> RetrievalError:
        return RetrievalError(
            "Another process changed this document while it was being replaced. It can stay "
            "hidden until you send the upload again",
            reason="write_conflict",
        )

    async def _delete(self, selector: models.Filter) -> None:
        await self._persist(
            lambda: self._client.delete(
                self._collection,
                points_selector=models.FilterSelector(filter=selector),
                wait=True,
            )
        )

    # --- Recovery of interrupted writes ------------------------------------------------

    async def _unfinished(self) -> list[DocumentKey]:
        """Every document that has hidden chunks."""
        await self._ensure_collection(create=False)
        documents: set[DocumentKey] = set()
        offset: Any = None
        while True:
            with self._qdrant_errors():
                points, offset = await self._client.scroll(
                    self._collection,
                    scroll_filter=models.Filter(must_not=[PUBLISHED]),
                    limit=1000,
                    offset=offset,
                    with_payload=["tenant_id", "document_id"],
                    with_vectors=False,
                )
            for point in points:
                payload = point.payload or {}
                documents.add((str(payload.get("tenant_id")), str(payload.get("document_id"))))
            if offset is None:
                return sorted(documents)

    @staticmethod
    def _complete(stored: StoredDocument) -> tuple[str, StoredDocument] | None:
        """The one hidden version whose chunks are all stored, as ``(write id, chunks)``."""
        versions: dict[str, StoredDocument] = defaultdict(dict)
        for point, state in stored.items():
            if state.get(PENDING_KEY):
                versions[state[PENDING_KEY]][point] = state
        complete = [
            (marker.rpartition(":")[0], chunks)
            for marker, chunks in versions.items()
            if marker.rpartition(":")[2] == str(len(chunks))
        ]
        return complete[0] if len(complete) == 1 else None

    @staticmethod
    def _served(stored: StoredDocument) -> bool:
        return any(not state.get(PENDING_KEY) for state in stored.values())

    async def interrupted_writes(self) -> list[InterruptedWrite]:
        """Documents with hidden chunks, including any upload that is running right now."""
        writes = []
        for document in await self._unfinished():
            stored = await self._stored(document)
            complete = self._complete(stored) is not None
            writes.append(
                InterruptedWrite(*document, complete=complete, served=self._served(stored))
            )
        return writes

    async def finish_interrupted_writes(self) -> list[InterruptedWrite]:
        """Settle what can be settled without the source; return what is still unfinished.

        A version that was stored completely is published. Leftovers beside a version that
        is still served are deleted. A document with neither stays hidden and must be sent
        again. One that cannot be settled now is logged and does not stop the others. An
        upload of the same document that is running in another process fails with a conflict.
        """

        async def settle(document: DocumentKey) -> None:
            stored = await self._stored(document)
            complete = self._complete(stored)
            if complete is not None:
                write_id, version = complete
                await self._publish(document, write_id, version, stored)
            elif self._served(stored):
                leftovers = self._document_filter(*document)
                await self._delete(models.Filter(must=[leftovers], must_not=[PUBLISHED]))

        async def work() -> None:
            documents = await self._unfinished()
            failed = await self._each(documents, settle)
            if failed:
                error = _failure(failed, len(documents))
                logger.error(
                    "qdrant_write_failed",
                    operation="finish_interrupted_writes",
                    error_class=type(error).__name__,
                    reason=error.reason,
                    detail=str(error),
                )

        await self._exclusive(work, operation="finish_interrupted_writes")
        return await self.interrupted_writes()

    # --- Search -------------------------------------------------------------------------

    @staticmethod
    def _access(tenant_id: str, groups: Sequence[str] | None) -> list[models.Condition]:
        """Tenant isolation and, unless ``groups`` is None, the document ACL."""
        must: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))
        ]
        if groups is None:
            return must
        # ``is_empty`` is answered by the index. The equivalent ``values_count`` reads the payload
        # of every point from disk, so a narrow search gets slower as the collection grows.
        acl: list[models.Condition] = [
            models.IsEmptyCondition(is_empty=models.PayloadField(key="allowed_groups"))
        ]
        if groups:
            acl.append(
                models.FieldCondition(key="allowed_groups", match=models.MatchAny(any=list(groups)))
            )
        return [*must, models.Filter(should=acl)]

    @staticmethod
    def _filter(query: QueryRequest, principal: Principal) -> models.Filter:
        must = QdrantRetriever._access(principal.tenant_id, principal.groups)
        if query.as_of:
            must.append(
                models.FieldCondition(
                    key="published_day", range=models.Range(lte=query.as_of.toordinal())
                )
            )
        must.append(PUBLISHED)
        return models.Filter(must=must)

    async def search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
        try:
            with self._qdrant_errors():
                hits = await self._search(query, principal)
        except RetrievalError:
            self._validated = False
            raise
        self._validated = True
        return hits

    async def _read(self, call: Callable[[], Awaitable[T]]) -> T:
        """One step of a search, repeated within the deadline if Qdrant is briefly unavailable."""

        async def attempt() -> T:
            with self._qdrant_errors():
                return await call()

        return await call_with_retries(
            attempt,
            self._retry,
            operation="qdrant_search",
            retryable=lambda exc: (
                isinstance(exc, RetrievalError) and exc.reason == "index_unavailable"
            ),
        )

    async def _query_vector(self, question: str) -> list[float]:
        """Validate the collection and embed the question.

        The two calls overlap, so validating every search costs no latency. A collection
        that was not compatible last time is validated first, without paying for an embedding.
        """
        text = [self._settings.embedding_query_prefix + question]
        if self._validated:
            return (await _both(self._read(self._compatible), self._embed(text)))[0]
        await self._read(self._compatible)
        return (await self._embed(text))[0]

    async def _search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
        fusion = self._settings.retrieval_fusion
        query_filter = self._filter(query, principal)
        limit = max(query.top_k * 4, 20)
        prefetch: list[models.Prefetch] = []
        if fusion in {"hybrid", "dense"}:
            dense = await self._query_vector(query.question)
            if self._ann_profile is not None:
                prefetch.append(
                    ann.dense_prefetch(
                        dense,
                        query_filter=query_filter,
                        tenant_id=principal.tenant_id,
                        profile=self._ann_profile,
                        limit=limit,
                    )
                )
            else:
                params = models.SearchParams(
                    hnsw_ef=self._settings.qdrant_hnsw_ef,
                    quantization=models.QuantizationSearchParams(
                        ignore=self._settings.qdrant_quantization == "none",
                        rescore=True,
                        oversampling=self._settings.qdrant_oversampling,
                    ),
                )
                prefetch.append(
                    models.Prefetch(
                        query=dense, using="dense", filter=query_filter, limit=limit, params=params
                    )
                )
        else:
            await self._read(self._compatible)
        if fusion in {"hybrid", "sparse"}:
            sparse = _sparse(query.question, document=False)
            if self._ann_profile is not None:
                prefetch.append(
                    ann.sparse_prefetch(
                        sparse,
                        query_filter=query_filter,
                        tenant_id=principal.tenant_id,
                        limit=limit,
                    )
                )
            else:
                prefetch.append(
                    models.Prefetch(query=sparse, using="sparse", filter=query_filter, limit=limit)
                )
        weight = self._settings.qdrant_dense_weight
        fusion_query = ann.fusion_query(
            self._settings.qdrant_fusion_method,
            weights=[weight, 1.0] if fusion == "hybrid" and weight != 1.0 else None,
            k=self._settings.qdrant_rrf_k,
        )
        hits: list[Hit] = []
        rejected: Counter[str] = Counter()
        offset = 0
        # Refill past rejected points from the remaining fused candidates (bounded by the
        # prefetch pool); the common, clean case still costs a single top_k request.
        while len(hits) < query.top_k and offset < limit:
            page = min(query.top_k - len(hits), limit - offset)
            result = await self._read(
                partial(
                    self._client.query_points,
                    self._collection,
                    prefetch=prefetch,
                    query=fusion_query,
                    query_filter=query_filter,
                    limit=page,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )
            offset += len(result.points)
            for point in result.points:
                payload = point.payload or {}
                try:
                    chunk = Chunk.model_validate(payload)
                except ValidationError:
                    rejected["invalid_payload"] += 1
                    continue
                if not isinstance(payload.get("allowed_groups"), list):
                    # The filter and the model read a missing ACL as "visible to the tenant".
                    rejected["missing_acl"] += 1
                    continue
                if payload.get(PENDING_KEY):
                    rejected["pending_write"] += 1
                    continue
                if (
                    chunk.tenant_id != principal.tenant_id
                    or (
                        chunk.allowed_groups
                        and not set(chunk.allowed_groups) & set(principal.groups)
                    )
                    or (query.as_of and chunk.published_at > query.as_of)
                ):
                    rejected["filter_violation"] += 1
                    continue
                if not math.isfinite(point.score):
                    rejected["invalid_score"] += 1
                    continue
                hits.append(Hit(chunk=chunk, score=point.score))
            if len(result.points) < page:
                break
        if rejected:
            for reason, count in rejected.items():
                self._rejected_points.labels(reason).inc(count)
            # Counts only: payloads and point IDs may identify restricted documents.
            logger.warning(
                "qdrant_points_rejected",
                collection=self._collection,
                reasons=dict(rejected),
                returned=len(hits),
                requested=query.top_k,
            )
        return hits[: query.top_k]

    def collectors(self) -> list[PrometheusCounter]:
        """Metrics owned by this retriever, for registration in the app registry."""
        return [self._rejected_points]

    async def ready(self) -> bool:
        """Read-only: never creates, alters or waits for writers. Logs each new reason once."""
        try:
            await self._ensure_collection(create=False)
        except Exception as exc:
            known = isinstance(exc, RetrievalError)
            detail = str(exc) if known else type(exc).__name__
            if detail != self._not_ready:
                self._not_ready = detail
                logger.warning(
                    "retrieval_not_ready",
                    reason=getattr(exc, "reason", "retrieval_failed"),
                    detail=detail,
                )
            return False
        self._not_ready = ""
        return True

    async def close(self) -> None:
        if self._writes:
            await asyncio.wait(self._writes, timeout=WRITE_RETRY_SECONDS)
        try:
            await self._embedding_client.aclose()
        finally:
            await self._client.close()
