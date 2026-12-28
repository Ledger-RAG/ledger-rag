"""``ledger doctor``: check each dependency the way the engine uses it."""

import argparse
from collections.abc import Awaitable, Callable
from datetime import date

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Chunk, Principal, QueryRequest
from ledger_rag.generation.providers import ProviderError, make_provider
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError
from ledger_rag.retrieval.reranking import RerankingRetriever

Check = tuple[str, str, str]  # status ("ok", "warn", "FAIL"), name, detail


def _why(exc: Exception) -> str:
    """Engine errors are written for operators; anything else may quote content."""
    return str(exc) if isinstance(exc, ProviderError | RetrievalError) else type(exc).__name__


async def _check(name: str, hint: str, probe: Callable[[], Awaitable[str]]) -> Check:
    try:
        return "ok", name, await probe()
    except Exception as exc:  # Every failure is a finding, not a crash.
        return "FAIL", name, f"{_why(exc)}. {hint}"


async def _llm(settings: Settings) -> Check:
    if settings.provider == "extractive":
        return "warn", "llm", "none configured (LEDGER_PROVIDER=extractive quotes evidence only)"

    async def probe() -> str:
        # The primary alone: a failover would hide that it does not answer.
        provider = make_provider(settings.model_copy(update={"llm_fallback_provider": ""}))
        try:
            await provider.complete([{"role": "user", "content": "Reply with OK."}])
        finally:
            await provider.close()
        return f"{settings.llm_model} answered"

    return await _check(
        "llm", "Check LEDGER_LLM_BASE_URL, LEDGER_LLM_MODEL and LEDGER_LLM_API_KEY", probe
    )


async def _reranker(settings: Settings) -> Check:
    if not settings.reranker_url:
        return "ok", "reranker", "not configured"

    async def probe() -> str:
        chunk = Chunk(
            id="doctor",
            document_id="doctor",
            tenant_id="doctor",
            title="doctor",
            text="ledger",
            parent_text="ledger",
            source="urn:ledger:doctor",
            published_at=date(2000, 1, 1),
            ordinal=0,
            content_hash="doctor",
        )
        store = MemoryRetriever()
        await store.upsert([chunk])
        reranker = RerankingRetriever(store, settings)
        try:
            await reranker.search(
                QueryRequest(question="ledger"),
                Principal(subject="doctor", tenant_id="doctor"),
            )
        finally:
            await reranker.close()
        return "answered"

    return await _check("reranker", "Check LEDGER_RERANKER_URL and its key", probe)


async def _index(settings: Settings) -> list[Check]:
    if settings.retrieval_backend != "qdrant":
        return [("warn", "qdrant", "not used (LEDGER_RETRIEVAL_BACKEND=memory keeps no data)")]
    store = QdrantRetriever(settings)

    async def embed() -> str:
        size = await store.probe_embeddings()
        return f"{settings.embedding_model}, {size} dimensions"

    try:
        checks = [
            await _check(
                "embeddings",
                "Check LEDGER_EMBEDDING_BASE_URL, LEDGER_EMBEDDING_MODEL and "
                "LEDGER_EMBEDDING_DIMENSIONS",
                embed,
            )
        ]
        name = settings.qdrant_collection
        try:
            count = await store.count()
        except RetrievalError as exc:
            if exc.reason == "index_missing":
                checks.append(("ok", "qdrant", "reachable"))
                checks.append(
                    ("warn", "index", f"{name} does not exist yet; ledger ingest creates it")
                )
            elif exc.reason == "index_incompatible":
                checks.append(("ok", "qdrant", "reachable"))
                checks.append(("FAIL", "index", str(exc)))
            else:
                checks.append(("FAIL", "qdrant", f"{exc}. Check LEDGER_QDRANT_URL and its key"))
        except Exception as exc:
            checks.append(("FAIL", "qdrant", f"{_why(exc)}. Check LEDGER_QDRANT_URL and its key"))
        else:
            checks.append(("ok", "qdrant", "reachable"))
            checks.append(("ok", "index", f"{name}: identity matches, {count} chunks"))
        return checks
    finally:
        await store.close()


async def run(settings: Settings, args: argparse.Namespace) -> int:
    checks = [await _llm(settings), *await _index(settings), await _reranker(settings)]
    for status, name, detail in checks:
        print(f"{status:<5} {name:<11} {detail}")
    return 1 if any(status == "FAIL" for status, _, _ in checks) else 0
