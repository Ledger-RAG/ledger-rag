"""Company names of the indexed documents, per tenant and ACL.

The names come from the chunks a principal may read, so one tenant's (or group's)
companies are never recognized for another. Reading them takes time in proportion to the
index, so a question waits only briefly for the first read and never for a refresh; until
the names are there it is analyzed without them, as in a corpus that declares none.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import structlog

from ledger_rag.core.contracts import Retriever
from ledger_rag.core.models import Principal
from ledger_rag.planning.analysis import Gazetteer

logger = structlog.get_logger(__name__)
# Distinct (tenant, groups) combinations kept at once.
MAX_CACHED = 256
MAX_READS = 2
# A read is repeated at most this rarely, relative to how long it took.
REFRESH_FACTOR = 100

Key = tuple[str, frozenset[str]]
Heads = Callable[[str, Sequence[str]], Awaitable[list[Mapping[str, Any]]]]


class CorpusCompanies:
    def __init__(self, heads: Heads, *, ttl_seconds: float = 60.0) -> None:
        self._heads = heads
        self._ttl = ttl_seconds
        self._cache: dict[Key, tuple[float, Gazetteer]] = {}
        self._loading: dict[Key, asyncio.Task[Gazetteer]] = {}
        self._reads = asyncio.Semaphore(MAX_READS)

    @classmethod
    def from_retriever(cls, retriever: Retriever) -> "CorpusCompanies | None":
        """The index behind ``retriever``'s decorators, if it can list its documents."""
        store: Any = retriever
        while store is not None:
            if (heads := getattr(store, "document_heads", None)) is not None:
                return cls(heads)
            store = getattr(store, "__dict__", {}).get("inner")
        return None

    async def gazetteer(self, principal: Principal, *, wait_seconds: float = 1.0) -> Gazetteer:
        key = (principal.tenant_id, frozenset(principal.groups))
        cached = self._cache.get(key)
        if cached is not None and time.monotonic() < cached[0]:
            return cached[1]
        task = self._loading.get(key)
        if task is None:
            task = self._loading[key] = asyncio.create_task(self._load(key))
            task.add_done_callback(self._report)
        if cached is not None:
            return cached[1]
        # A caller that gives up must not cancel the load others are waiting for.
        done, _ = await asyncio.wait({task}, timeout=wait_seconds)
        if done:
            return task.result()
        logger.info("corpus_companies_pending", waited_ms=round(wait_seconds * 1000))
        return Gazetteer()

    async def _load(self, key: Key) -> Gazetteer:
        try:
            async with self._reads:
                started = time.monotonic()
                heads = await self._heads(key[0], sorted(key[1]))
                gazetteer = await asyncio.to_thread(Gazetteer.from_index, heads)
        except BaseException:
            # Never keep serving names that can no longer be checked against the index.
            self._cache.pop(key, None)
            raise
        finally:
            self._loading.pop(key, None)
        now = time.monotonic()
        keep = max(self._ttl, REFRESH_FACTOR * (now - started))
        self._cache[key] = (now + keep, gazetteer)
        while len(self._cache) > MAX_CACHED:
            del self._cache[next(iter(self._cache))]
        return gazetteer

    @staticmethod
    def _report(task: "asyncio.Task[Gazetteer]") -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning("corpus_companies_unavailable", error_class=type(error).__name__)

    async def close(self) -> None:
        tasks = list(self._loading.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
