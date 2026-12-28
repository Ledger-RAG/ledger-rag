import asyncio
import hashlib
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Annotated, Any

import httpx
import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from ledger_rag.api.errors import classify, log_failure
from ledger_rag.api.streaming import SendEvent, buffered_events
from ledger_rag.core.config import Settings, get_settings
from ledger_rag.core.contracts import Provider, Retriever
from ledger_rag.core.models import (
    AccessUpdate,
    Activity,
    Answer,
    Chunk,
    Document,
    IngestRequest,
    Principal,
    Profile,
    QueryRequest,
    StreamError,
)
from ledger_rag.core.retry import request_deadline
from ledger_rag.generation.evidence import evidence_event
from ledger_rag.generation.providers import ProviderError
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.mcp_adapter.server import MCPAdapter, MCPRoute
from ledger_rag.observability.audit import AuditEventType, AuditLogger, AuditWriteError
from ledger_rag.observability.telemetry import (
    BodyTooLarge,
    Metrics,
    RequestMiddleware,
    configure_telemetry,
)
from ledger_rag.orchestration.crag import CragError
from ledger_rag.orchestration.service import RagService
from ledger_rag.retrieval.memory import make_retriever
from ledger_rag.retrieval.qdrant import RetrievalError
from ledger_rag.security.auth import Authenticator
from ledger_rag.security.boundary import (
    BLOCKED_DETAIL,
    OVERSIZED_DETAIL,
    FailureAuditGate,
    audit_doc_ids,
    audit_evidence,
    audit_query,
    authenticate_audited,
    flush_failures,
    make_audit_logger,
    make_redactor,
    record_failure,
    record_pii,
    screen_evidence,
    screen_query,
    screens_responses,
)
from ledger_rag.security.pii import PiiMode, PiiRedactor
from ledger_rag.security.ratelimit import (
    VOICE_ROLE,
    Bucket,
    BucketLimits,
    BucketPolicy,
    InMemoryRateLimiter,
    RateLimiter,
)
from ledger_rag.voice.speech import SpeechToText, TextToSpeech
from ledger_rag.voice.transport import VoiceRuntime, make_voice_runtime
from ledger_rag.voice.transport import router as voice_router

logger = structlog.get_logger()


def api_chunks(settings: Settings, document: Document) -> list[Chunk]:
    """Chunk with the served collection's profile, so API writes match its identity.

    v3 needs a cached LLM summary that only the corpus pipeline produces; the API
    refuses rather than writing chunks rendered for another profile.
    """
    if settings.chunk_profile == "v3":
        raise HTTPException(
            409, "Chunk profile v3 collections are written by the corpus pipeline only"
        )
    return chunk_document(document, profile=settings.chunk_profile)


@dataclass
class Runtime:
    settings: Settings
    service: RagService
    auth: Authenticator
    limiter: RateLimiter
    slots: asyncio.Semaphore
    metrics: Metrics
    voice: VoiceRuntime | None = None
    pii: PiiRedactor | None = None
    audit: AuditLogger | None = None
    failure_gate: FailureAuditGate | None = None
    voice_slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(8))


@dataclass
class Mutation:
    """What an admin write reports to the audit log when it returns."""

    decisions: dict[str, str | int]
    outcome: str = "success"


class SlotStreamingResponse(StreamingResponse):
    """Holds a capacity slot, taken before the 200 headers, until the stream ends."""

    def __init__(
        self, content: AsyncIterator[str], *, release: Callable[[], None], **kwargs: Any
    ) -> None:
        super().__init__(content, **kwargs)
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


async def unless_disconnected(request: Request, work: Coroutine[Any, Any, Answer]) -> Answer | None:
    """Run ``work``, cancelling it (and returning None) if the client hangs up first."""

    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(disconnected())
    try:
        await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        return task.result() if task.done() else None
    finally:
        task.cancel()
        watcher.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


def rate_limits(settings: Settings) -> dict[Bucket, BucketLimits]:
    """Quotas per bucket; ``rate_limit_per_minute`` stays the per-principal chat limit."""
    return {
        Bucket.CHAT: BucketLimits(
            BucketPolicy.per_minute(settings.rate_limit_per_minute),
            BucketPolicy.per_minute(settings.rate_limit_chat_tenant_per_minute),
        ),
        Bucket.VOICE: BucketLimits(
            BucketPolicy.per_minute(settings.rate_limit_voice_principal_per_minute),
            BucketPolicy.per_minute(settings.rate_limit_voice_tenant_per_minute),
        ),
        Bucket.ADMIN: BucketLimits(
            BucketPolicy.per_minute(settings.rate_limit_admin_principal_per_minute),
            BucketPolicy.per_minute(settings.rate_limit_admin_tenant_per_minute),
        ),
    }


def create_app(
    settings: Settings | None = None,
    retriever: Retriever | None = None,
    provider: Provider | None = None,
    stt: SpeechToText | None = None,
    tts: TextToSpeech | None = None,
    audit: AuditLogger | None = None,
) -> FastAPI:
    """``audit`` injects a logger (for example over an in-memory sink in tests); otherwise
    one is built from ``LEDGER_AUDIT_LOG_PATH`` and auditing is off when that is unset."""
    audit_sink = audit

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()
        telemetry = configure_telemetry(resolved)
        store = retriever
        if store is None:
            store = make_retriever(resolved)
        backend = provider
        if backend is None:
            from ledger_rag.generation.providers import make_provider

            backend = make_provider(resolved)
        voice: VoiceRuntime | None = None
        service: RagService | None = None
        try:
            bootstrap = getattr(store, "bootstrap", None)
            if resolved.qdrant_bootstrap_on_startup and bootstrap is not None:
                # Readiness is read-only; provisioning is this explicit startup step.
                await bootstrap()
            if resolved.seed_path:
                if resolved.environment == "production":
                    raise ValueError(
                        "Seed data is disabled in production; use authenticated ingestion"
                    )
                documents = [
                    Document.model_validate_json(line)
                    for line in resolved.seed_path.read_text().splitlines()
                    if line.strip()
                ]
                profile = resolved.chunk_profile
                if profile == "v3":
                    raise ValueError(
                        "Seed data cannot be chunked for profile v3 (it needs cached "
                        "summaries); build v3 collections with the corpus pipeline"
                    )
                await store.upsert(
                    [c for doc in documents for c in chunk_document(doc, profile=profile)]
                )
            metrics = Metrics()
            for collector in getattr(store, "collectors", list)():
                metrics.registry.register(collector)
            if resolved.voice_enabled:
                voice = make_voice_runtime(resolved, metrics.registry, stt, tts)
            pii = make_redactor(resolved)
            audit = audit_sink if audit_sink is not None else make_audit_logger(resolved)
            service = RagService(resolved, store, backend, pii=pii, audit=audit)
            app.state.runtime = Runtime(
                settings=resolved,
                service=service,
                auth=Authenticator(resolved),
                limiter=InMemoryRateLimiter(
                    rate_limits(resolved), capacity=resolved.rate_limit_capacity
                ),
                slots=asyncio.Semaphore(resolved.max_concurrent_queries),
                voice_slots=asyncio.Semaphore(resolved.max_concurrent_voice_queries),
                metrics=metrics,
                voice=voice,
                pii=pii,
                audit=audit,
                failure_gate=FailureAuditGate(),
            )
            logger.info(
                "service_started",
                environment=resolved.environment,
                retrieval=resolved.retrieval_backend,
                provider=resolved.provider,
                # Effective state of the controls a mistyped variable would silently leave off.
                auth=resolved.auth_mode,
                pii=resolved.pii_mode,
                audit=audit is not None,
                tracing=bool(resolved.otlp_endpoint),
                external_data=resolved.external_data_enabled,
            )
            async with AsyncExitStack() as stack:
                if resolved.mcp_enabled:
                    adapter = MCPAdapter(resolved)
                    app.state.mcp = adapter
                    await stack.enter_async_context(adapter.manager.run())
                yield
            # Suppressed rejection counts are written before the process exits.
            try:
                await flush_failures(audit, app.state.runtime.failure_gate, everything=True)
            except AuditWriteError:
                logger.error("audit_write_failure", phase="shutdown")
        finally:
            if service is not None:
                await service.close()
            await store.close()
            await backend.close()
            if voice is not None:
                await voice.close()
            if telemetry:
                await asyncio.to_thread(telemetry.shutdown)

    app = FastAPI(title="Ledger RAG", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestMiddleware)
    app.include_router(voice_router)

    app.router.routes.append(Route("/mcp", endpoint=MCPRoute(), methods=["GET", "POST", "DELETE"]))

    @app.get("/.well-known/oauth-protected-resource/mcp", include_in_schema=False)
    @app.get("/.well-known/oauth-protected-resource", include_in_schema=False)
    async def protected_resource() -> JSONResponse:
        adapter = getattr(app.state, "mcp", None)
        if adapter is None:
            raise HTTPException(404, "Not found")
        return JSONResponse(adapter.metadata())

    def runtime(request: Request) -> Runtime:
        state: Runtime = request.app.state.runtime
        return state

    async def query_bucket(request: Request, principal: Principal) -> Bucket:
        """The quota a query spends, read from the (already buffered) body's profile."""
        try:
            body = await request.json()
        except ValueError:
            return Bucket.CHAT
        voice = isinstance(body, dict) and body.get("profile") == Profile.VOICE.value
        return Bucket.VOICE if voice and VOICE_ROLE in principal.roles else Bucket.CHAT

    def identity(fixed: Bucket | None, role: str) -> Callable[..., Coroutine[Any, Any, Principal]]:
        async def dependency(
            request: Request, authorization: Annotated[str | None, Header()] = None
        ) -> Principal:
            state = runtime(request)
            request_id = request.state.request_id
            principal = await authenticate_audited(
                state.auth,
                state.audit,
                authorization,
                request_id=request_id,
                gate=state.failure_gate,
            )
            # Role before quota: a caller without the role must not spend the role's
            # tenant-wide bucket. Its rejections are bounded by the failure-audit gate.
            if role not in principal.roles:
                await record_failure(
                    state.audit,
                    state.failure_gate,
                    AuditEventType.AUTH_FAILURE,
                    outcome="missing_role",
                    principal=principal,
                    request_id=request_id,
                )
                raise HTTPException(403, f"{role} role required")
            bucket = fixed or await query_bucket(request, principal)
            decision = await state.limiter.acquire(bucket, principal.tenant_id, principal.subject)
            request.state.rate_limit_headers = decision.headers()
            if not decision.allowed:
                await record_failure(
                    state.audit,
                    state.failure_gate,
                    AuditEventType.RATE_LIMITED,
                    outcome="denied",
                    principal=principal,
                    request_id=request_id,
                    decisions={"bucket": decision.bucket.value, "scope": decision.scope},
                )
                decision.raise_if_denied()
            return principal

        return dependency

    Reader = Annotated[Principal, Depends(identity(None, "reader"))]
    Admin = Annotated[Principal, Depends(identity(Bucket.ADMIN, "admin"))]

    def observe(state: Runtime, answer: Answer) -> None:
        profile = answer.profile.value
        state.metrics.retrieval.labels(profile).observe(answer.retrieval_ms / 1000)
        state.metrics.generation.labels(profile).observe(answer.generation_ms / 1000)
        if answer.abstained:
            state.metrics.abstentions.labels(profile).inc()

    async def acquire_slot(
        state: Runtime, profile: Profile = Profile.CHAT, principal: Principal | None = None
    ) -> Callable[[], None]:
        """Take a capacity slot or answer 503; returns the release."""
        phone = profile == Profile.VOICE and principal and VOICE_ROLE in principal.roles
        slots = state.voice_slots if phone else state.slots
        try:
            await asyncio.wait_for(slots.acquire(), timeout=0.01)
        except TimeoutError as exc:
            raise HTTPException(
                503, "Service is at capacity", headers={"Retry-After": "1"}
            ) from exc
        return slots.release

    @asynccontextmanager
    async def slot(
        state: Runtime, profile: Profile = Profile.CHAT, principal: Principal | None = None
    ) -> AsyncIterator[None]:
        release = await acquire_slot(state, profile, principal)
        try:
            yield
        finally:
            release()

    async def dependency_failure(request: Request, exc: Exception) -> JSONResponse:
        failure = classify(exc)
        log_failure("upstream_failure", exc, failure)
        return JSONResponse(
            status_code=failure.status,
            content={"detail": failure.detail},
            headers=failure.headers,
        )

    # AuditWriteError fails closed: an unaudited action is not released to the caller.
    # Anything unlisted reaches RequestMiddleware, which logs no message and returns 500.
    for error in (AuditWriteError, ProviderError, RetrievalError, CragError, httpx.HTTPError):
        app.add_exception_handler(error, dependency_failure)

    @app.exception_handler(BodyTooLarge)
    async def too_large(request: Request, exc: BodyTooLarge) -> JSONResponse:
        logger.warning("request_body_too_large")
        return JSONResponse(status_code=413, content={"detail": "Request body exceeds 2 MB"})

    @app.exception_handler(ValueError)
    async def invalid_upstream(request: Request, exc: ValueError) -> JSONResponse:
        logger.error("invalid_upstream_response", error_class=type(exc).__name__)
        return JSONResponse(status_code=502, content={"detail": "Invalid upstream response"})

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def ready(request: Request) -> dict[str, str]:
        state = runtime(request)
        try:
            async with asyncio.timeout(3):
                healthy = await state.service.retriever.ready()
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("readiness_dependency_failure", error_class=type(exc).__name__)
            raise HTTPException(503, "Retrieval dependency unavailable") from exc
        if not healthy:
            raise HTTPException(503, "Retrieval dependency unavailable")
        if state.audit is not None and not await asyncio.to_thread(state.audit.healthy):
            raise HTTPException(503, "Audit log unavailable")
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request, principal: Admin) -> Response:
        return Response(
            generate_latest(runtime(request).metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.post("/v1/documents", status_code=201)
    async def ingest(payload: IngestRequest, request: Request, principal: Admin) -> dict[str, int]:
        state = runtime(request)
        if any(doc.tenant_id != principal.tenant_id for doc in payload.documents):
            raise HTTPException(403, "Cross-tenant ingestion is forbidden")
        keys = [(doc.tenant_id, doc.id) for doc in payload.documents]
        if len(keys) != len(set(keys)):
            raise HTTPException(422, "Duplicate document identifiers in batch")
        documents = await screen_documents(state, payload.documents, principal, request)
        chunks = [chunk for document in documents for chunk in api_chunks(state.settings, document)]
        doc_ids = audit_doc_ids(doc.id for doc in documents)
        decisions: dict[str, str | int] = {"documents": len(documents), "chunks": len(chunks)}
        async with (
            slot(state),
            audited(state, AuditEventType.DOCUMENT_INGEST, principal, request, doc_ids, decisions),
        ):
            try:
                async with request_deadline(state.settings.ingest_deadline_seconds):
                    await state.service.retriever.upsert(chunks)
            except TimeoutError as exc:
                raise HTTPException(504, "Ingestion deadline exceeded") from exc
        logger.info("documents_ingested", document_count=len(documents), chunk_count=len(chunks))
        return {"documents": len(documents), "chunks": len(chunks)}

    @asynccontextmanager
    async def audited(
        state: Runtime,
        event_type: AuditEventType,
        principal: Principal,
        request: Request,
        doc_ids: list[str],
        decisions: dict[str, str | int],
    ) -> AsyncIterator[Mutation]:
        """Record ``pending`` before the write and its outcome after, whatever it was."""
        await record_mutation(state, event_type, principal, request, doc_ids, "pending", decisions)
        mutation = Mutation(dict(decisions))
        try:
            yield mutation
        except BaseException as exc:
            timed_out = isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError)
            # The original failure matters more than a failed outcome write.
            with suppress(AuditWriteError):
                await record_mutation(
                    state,
                    event_type,
                    principal,
                    request,
                    doc_ids,
                    "timeout" if timed_out else "failed",
                    decisions,
                )
            raise
        await record_mutation(
            state, event_type, principal, request, doc_ids, mutation.outcome, mutation.decisions
        )

    async def record_mutation(
        state: Runtime,
        event_type: AuditEventType,
        principal: Principal,
        request: Request,
        doc_ids: list[str],
        outcome: str,
        decisions: Mapping[str, str | int],
    ) -> None:
        """Admin mutations are audited twice: ``pending`` before the write (fail closed, no
        change) and the outcome after it. A failed outcome write leaves the durable intent,
        so an operator reconciles it instead of assuming the change did not happen."""
        if state.audit is None:
            return
        await state.audit.arecord(
            event_type,
            principal=principal,
            request_id=request.state.request_id,
            doc_ids=doc_ids,
            outcome=outcome,
            decisions=decisions,
        )

    async def screen_documents(
        state: Runtime, documents: list[Document], principal: Principal, request: Request
    ) -> list[Document]:
        """Redact title, text and source (or, in block mode, reject the whole batch) before chunking
        and embedding. Redacted documents are validated again: placeholders can outgrow a
        bound, and that is a client error, not a silently truncated document."""
        pii = state.pii
        if pii is None or pii.policy.mode is PiiMode.OFF:
            return documents
        screens = [
            (pii.process(doc.title), pii.process(doc.text), pii.process(doc.source))
            for doc in documents
        ]
        totals: dict[str, int] = {}
        flagged: list[str] = []
        blocked = False
        for doc, results in zip(documents, screens, strict=True):
            if not any(result.total for result in results):
                continue
            flagged.append(doc.id)
            for result in results:
                blocked = blocked or result.blocked
                for kind, count in result.counts.items():
                    totals[kind] = totals.get(kind, 0) + count
        if not flagged:
            return documents
        redacted: list[Document] = []
        if not blocked:
            try:
                redacted = [
                    Document.model_validate(
                        {
                            **doc.model_dump(),
                            "title": title.text,
                            "text": text.text,
                            "source": source.text,
                        }
                    )
                    if title.total or text.total or source.total
                    else doc
                    for doc, (title, text, source) in zip(documents, screens, strict=True)
                ]
            except ValidationError:
                redacted = []
        await record_pii(
            state.audit,
            pii,
            principal,
            totals,
            blocked=blocked or not redacted,
            boundary="ingest",
            request_id=request.state.request_id,
            doc_ids=flagged,
        )
        if blocked:
            raise HTTPException(400, "Document blocked by PII policy")
        if not redacted:
            raise HTTPException(422, OVERSIZED_DETAIL)
        return redacted

    def _audit_id(document_id: str) -> str:
        # Correlates log lines without writing document identifiers to logs.
        return hashlib.sha256(document_id.encode()).hexdigest()[:12]

    @app.patch("/v1/documents/{document_id:path}/acl")
    async def update_acl(
        document_id: str, payload: AccessUpdate, request: Request, principal: Admin
    ) -> dict[str, int]:
        """Change who can retrieve a document, effective immediately, without re-embedding."""
        state = runtime(request)
        doc_ids = audit_doc_ids([document_id])
        groups = len(payload.allowed_groups)
        async with (
            slot(state),
            audited(
                state,
                AuditEventType.ACL_CHANGE,
                principal,
                request,
                doc_ids,
                {"groups": groups},
            ) as mutation,
        ):
            changed = await state.service.retriever.update_document_acl(
                principal.tenant_id, document_id, list(payload.allowed_groups)
            )
            mutation.outcome = "success" if changed else "not_found"
            mutation.decisions["chunks"] = changed
        if not changed:
            raise HTTPException(404, "Document not found")
        logger.info(
            "document_acl_updated",
            document=_audit_id(document_id),
            chunks=changed,
            groups=len(payload.allowed_groups),
        )
        return {"chunks": changed}

    @app.delete("/v1/documents/{document_id:path}")
    async def delete_document(
        document_id: str, request: Request, principal: Admin
    ) -> dict[str, int]:
        """Erase every chunk of a document in the caller's tenant."""
        state = runtime(request)
        doc_ids = audit_doc_ids([document_id])
        async with (
            slot(state),
            audited(
                state, AuditEventType.DOCUMENT_DELETE, principal, request, doc_ids, {}
            ) as mutation,
        ):
            deleted = await state.service.retriever.delete_document(
                principal.tenant_id, document_id
            )
            mutation.outcome = "success" if deleted else "not_found"
            mutation.decisions["chunks"] = deleted
        if not deleted:
            raise HTTPException(404, "Document not found")
        logger.info("document_deleted", document=_audit_id(document_id), chunks=deleted)
        return {"chunks": deleted}

    async def screened(
        state: Runtime, payload: QueryRequest, principal: Principal, request: Request
    ) -> QueryRequest:
        """Ingress PII screen: redacted request, or a 400 that never echoes matched spans."""
        if state.pii is None:
            return payload
        result = await screen_query(
            state.pii, state.audit, payload, principal, request_id=request.state.request_id
        )
        if result.blocked:
            raise HTTPException(400, BLOCKED_DETAIL)
        return result.query

    @app.post("/v1/query", response_model=Answer)
    async def query(
        payload: QueryRequest, request: Request, principal: Reader
    ) -> Answer | Response:
        state = runtime(request)
        payload = await screened(state, payload, principal, request)

        async def answer_query() -> Answer:
            async with request_deadline(
                state.settings.query_deadline_seconds, voice=payload.profile == Profile.VOICE
            ):
                hits, retrieval_ms = await state.service.retrieve(payload, principal)
                return await state.service.generate(
                    payload, hits, retrieval_ms, request.state.request_id, principal
                )

        async with slot(state, payload.profile, principal):
            try:
                answer = await unless_disconnected(request, answer_query())
            except TimeoutError as exc:
                logger.warning("query_deadline_exceeded")
                raise HTTPException(504, "Query deadline exceeded") from exc
        if answer is None:
            logger.info("query_cancelled_by_client")
            return Response(status_code=499)
        observe(state, answer)
        await audit_query(
            state.audit,
            principal,
            answer,
            payload,
            request_id=request.state.request_id,
            channel="rest",
        )
        return answer

    @app.post("/v1/query/stream")
    async def stream(
        payload: QueryRequest, request: Request, principal: Reader
    ) -> StreamingResponse:
        state = runtime(request)
        payload = await screened(state, payload, principal, request)
        release = await acquire_slot(state, payload.profile, principal)

        async def produce(send: SendEvent) -> None:
            async def on_activity(event: Activity) -> None:
                await send(f"event: activity\ndata: {event.model_dump_json(exclude_none=True)}\n\n")

            outcome = "cancelled"
            try:
                async with request_deadline(
                    state.settings.query_deadline_seconds,
                    voice=payload.profile == Profile.VOICE,
                ):
                    hits, retrieval_ms = await state.service.retrieve(
                        payload, principal, on_activity=on_activity
                    )
                    evidence = evidence_event(request.state.request_id, retrieval_ms, hits)
                    if state.pii is not None and screens_responses(state.pii, state.settings):
                        evidence = await screen_evidence(
                            state.pii,
                            state.audit,
                            evidence,
                            principal,
                            request_id=request.state.request_id,
                        )
                    # Audited before release: a failed write means no evidence leaves.
                    await audit_evidence(
                        state.audit,
                        principal,
                        (citation.document_id for citation in evidence.citations),
                        as_of=payload.as_of,
                        request_id=request.state.request_id,
                        channel="stream",
                    )
                    await send(f"event: evidence\ndata: {evidence.model_dump_json()}\n\n")
                    answer = await state.service.generate(
                        payload,
                        hits,
                        retrieval_ms,
                        request.state.request_id,
                        principal,
                        on_activity=on_activity,
                    )
                    observe(state, answer)
                    # Audit first: a failed write becomes ``event: error``, never an
                    # unaudited answer.
                    await audit_query(
                        state.audit,
                        principal,
                        answer,
                        payload,
                        request_id=request.state.request_id,
                        channel="stream",
                    )
                    await send(f"event: answer\ndata: {answer.model_dump_json()}\n\n")
                    outcome = "abstained" if answer.abstained else "answered"
                    await send("event: done\ndata: {}\n\n")
            except Exception as exc:
                failure = classify(exc)
                outcome = failure.code
                log_failure("stream_failure", exc, failure)
                error_event = StreamError(
                    code=failure.code,
                    detail="Stream failed; do not treat partial events as a final answer",
                    request_id=request.state.request_id,
                    retry_after=failure.retry_after,
                )
                await send(
                    f"event: error\ndata: {error_event.model_dump_json(exclude_none=True)}\n\n"
                )
            finally:
                state.metrics.stream_outcomes.labels(outcome).inc()

        return SlotStreamingResponse(
            buffered_events(produce),
            release=release,
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
