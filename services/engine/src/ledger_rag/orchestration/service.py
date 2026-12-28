import asyncio
import time
from functools import partial

import structlog
from opentelemetry.trace import Span

from ledger_rag.core.config import Settings
from ledger_rag.core.contracts import Provider, Retriever
from ledger_rag.core.models import (
    MAX_ANSWER_CHARS,
    MAX_CALCULATIONS,
    Answer,
    Calculation,
    Citation,
    Hit,
    Principal,
    Profile,
    QueryRequest,
    Verification,
)
from ledger_rag.core.retry import time_remaining
from ledger_rag.external.service import ExternalData, ExternalSession
from ledger_rag.generation.abstention import AbstentionPolicy
from ledger_rag.generation.citations import citation_coverage, label_names
from ledger_rag.generation.evidence import (
    ABSTENTION,
    generation_messages,
    read_answer,
    validate_citations,
)
from ledger_rag.generation.verification import (
    AnswerVerifier,
    GroundednessVerifier,
    make_groundedness_verifier,
)
from ledger_rag.observability.audit import AuditLogger
from ledger_rag.observability.spans import safe_span
from ledger_rag.orchestration.activity import ActivityCallback, activity
from ledger_rag.orchestration.chat import ChatState, run_chat, solved_update, sources
from ledger_rag.orchestration.chat import initial_state as chat_state
from ledger_rag.orchestration.crag import (
    CragConfig,
    CragContext,
    ProviderEvidenceGrader,
    run_crag,
)
from ledger_rag.orchestration.crag import initial_state as crag_state
from ledger_rag.orchestration.numeric import NumericSolver
from ledger_rag.planning.decomposition import reciprocal_rank_fusion
from ledger_rag.planning.planner import Planner, make_planner, recall, remember
from ledger_rag.retrieval.memory import authorized
from ledger_rag.security.boundary import OutboundScreen, record_pii, screens_responses
from ledger_rag.security.pii import PiiRedactor

logger = structlog.get_logger()
# Kept back from the request deadline to validate and send an answer or an abstention.
FINISH_SECONDS = 0.25


class RagService:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        provider: Provider,
        *,
        groundedness: GroundednessVerifier | None = None,
        planner: Planner | None = None,
        pii: PiiRedactor | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.provider = provider
        self.verifier = AnswerVerifier(
            settings, groundedness or make_groundedness_verifier(settings)
        )
        # The extractive provider quotes evidence and cannot write a program.
        self.solver = (
            NumericSolver(settings, provider, self.verifier.policy)
            if settings.solver_enabled and settings.provider != "extractive"
            else None
        )
        self.abstention = AbstentionPolicy.from_settings(settings)
        self.planner = planner or make_planner(settings, provider, retriever)
        self.external = ExternalData.from_settings(settings)
        self.pii = pii
        self.audit = audit

    async def close(self) -> None:
        """Release clients the service owns: the planner and groundedness verifier.

        The retriever and provider are injected and closed by their owner.
        """
        try:
            await self.planner.close()
        finally:
            try:
                await self.verifier.close()
            finally:
                if self.external is not None:
                    await self.external.aclose()

    async def retrieve(
        self,
        query: QueryRequest,
        principal: Principal,
        *,
        on_activity: ActivityCallback | None = None,
    ) -> tuple[list[Hit], float]:
        start = time.perf_counter()
        async with activity(on_activity, "retrieval") as span:
            effective = (
                query.model_copy(update={"top_k": min(query.top_k, 3)})
                if query.profile == Profile.VOICE
                else query
            )
            if self.settings.planner_enabled:
                hits = await self._planned_search(effective, principal, span)
            else:
                remember(query, None)
                hits = await self.retriever.search(effective, principal)
            if any(not authorized(hit.chunk, principal, query) for hit in hits):
                logger.error("retrieval_authorization_violation")
                raise RuntimeError("Retriever returned unauthorized evidence")
            span.set_attribute("retrieval.hit_count", len(hits))
            span.set_attribute("rag.profile", query.profile.value)
        return hits, (time.perf_counter() - start) * 1000

    async def _planned_search(
        self, query: QueryRequest, principal: Principal, span: Span
    ) -> list[Hit]:
        """Rewrite/decompose, search sub-queries concurrently and fuse them with RRF.

        Only ``question`` (and a bounded ``top_k`` overfetch) differs between sub-queries;
        profile, ``as_of`` and the principal-derived filters are those of the request.
        """
        with safe_span("rag.plan") as plan_span:
            # Voice gets no LLM rewrite/decomposition; only the decision engine may be remote.
            plan = await self.planner.plan(query, principal)
            for key, value in plan.attributes().items():
                plan_span.set_attribute(key, value)
        remember(query, plan)
        span.set_attribute("rag.plan.subqueries", len(plan.subqueries))
        if plan.skip_retrieval:
            return []
        constrained = bool(plan.analysis.companies)
        if plan.subqueries == (query.question,) and not constrained:
            return await self.retriever.search(query, principal)
        # Overfetch only for chat; the voice budget keeps its top_k.
        fetch = query.top_k
        if constrained and query.profile == Profile.CHAT:
            fetch = min(10, 2 * query.top_k)
        searcher = self.planner.narrow(plan, principal)
        limit = asyncio.Semaphore(self.settings.planner_max_concurrency)

        async def search(question: str) -> list[Hit]:
            async with limit:
                sub = query.model_copy(update={"question": question, "top_k": fetch})
                return await self.retriever.search(sub, searcher)

        results = await asyncio.gather(*(search(q) for q in plan.subqueries))
        fused = reciprocal_rank_fusion(list(results), k=self.settings.planner_rrf_k, top_k=fetch)
        return self.planner.prefer(plan, fused)[: query.top_k]

    async def generate(
        self,
        query: QueryRequest,
        hits: list[Hit],
        retrieval_ms: float,
        request_id: str,
        principal: Principal | None = None,
        *,
        on_activity: ActivityCallback | None = None,
    ) -> Answer:
        if principal is not None and any(
            not authorized(hit.chunk, principal, query) for hit in hits
        ):
            raise RuntimeError("Unauthorized generation evidence")
        start = time.perf_counter()
        with safe_span("rag.generate") as span:
            span.set_attribute("gen_ai.request.model", self.provider.model)
            span.set_attribute("rag.profile", query.profile.value)
            state = (
                await self._chat(query, hits, principal, on_activity)
                if query.profile == Profile.CHAT
                else await self._voice(query, hits, on_activity)
            )
            content, citations = state["content"], state["citations"]
            calculations, verification = state["calculations"], state["verification"]
            tool_count = state["tool_count"]
            served = state["model"] or self.provider.model
            content, citations, verification = await self._screen_response(
                content, citations, calculations, verification, principal, request_id
            )
            decision = self.abstention.decide(
                content=content,
                hits=hits,
                verification=verification,
                citation_coverage=citation_coverage(
                    content, label_names(citation.title for citation in citations)
                ),
                tool_calls=tool_count,
                tool_errors=state["tool_errors"],
                out_of_scope=state["refused"],
            )
            if decision.abstained:
                # Nothing that points at evidence or echoes the rejected draft is emitted;
                # the decision keeps client-safe reason codes and the unsupported count.
                content, citations, calculations = "", [], []
                if verification is not None:
                    verification = verification.model_copy(update={"unsupported_numbers": []})
            span.set_attribute("rag.tool_calls", tool_count)
            span.set_attribute("rag.abstained", decision.abstained)
            if verification is not None:
                span.set_attribute("rag.verification", verification.status)
        elapsed = (time.perf_counter() - start) * 1000
        generation_ms = elapsed if hits or (query.profile == Profile.CHAT and principal) else 0
        calculations = calculations[-MAX_CALCULATIONS:]
        # One validated construction: bounds and evidence references are checked before
        # anything is emitted (model_copy elsewhere skips validation, so dump first).
        return Answer.model_validate(
            {
                "answer": content or ABSTENTION,
                "citations": [citation.model_dump() for citation in citations],
                "abstained": not bool(content),
                "profile": query.profile,
                "retrieval_ms": round(retrieval_ms, 3),
                "generation_ms": round(generation_ms, 3),
                "request_id": request_id,
                "model": served,
                "tool_calls": tool_count,
                "calculation": calculations[-1].model_dump() if calculations else None,
                "calculations": [calculation.model_dump() for calculation in calculations],
                "verification": verification.model_dump() if verification else None,
                "abstention": decision.model_dump(),
            }
        )

    async def _chat(
        self,
        query: QueryRequest,
        hits: list[Hit],
        principal: Principal | None,
        on_activity: ActivityCallback | None,
    ) -> ChatState:
        """Run the answer graph, with corrective retrieval in front of it when enabled."""
        settings = self.settings
        remaining = time_remaining()
        context = CragContext(
            query=query.model_copy(deep=True),
            principal=principal.model_copy(deep=True) if principal else None,
            provider=self.provider,
            retrieve=partial(self.retrieve, on_activity=on_activity),
            max_tool_rounds=settings.max_tool_rounds,
            on_activity=on_activity,
            verifier=self.verifier,
            solver=self.solver,
            external=(
                ExternalSession(
                    self.external,
                    principal.model_copy(deep=True),
                    self.external.as_of(query.as_of),
                    self.external.providers(principal),
                )
                if self.external is not None and principal is not None
                else None
            ),
            max_repairs=settings.chat_max_repairs,
            min_step_seconds=settings.chat_min_step_seconds,
            # Slightly before the request deadline, so that an optional step that runs out of
            # time ends in an abstention the client still receives.
            deadline=(
                None
                if remaining is None
                else time.monotonic() + remaining - min(FINISH_SECONDS, remaining * 0.05)
            ),
            config=CragConfig(
                max_retrieval_refinements=settings.crag_max_refinements,
                min_coverage=settings.crag_min_coverage,
                abstain_on_insufficient=settings.crag_abstain_on_insufficient,
            ),
            grader=ProviderEvidenceGrader(self.provider) if settings.crag_llm_grader else None,
            gazetteer=(
                await self.planner.corpus_gazetteer(principal)
                if settings.planner_enabled and settings.crag_enabled
                else self.planner.gazetteer
            ),
        )
        _, plan = recall(query)
        # A plan that retrieves nothing on purpose has no evidence to grade or to correct.
        if settings.crag_enabled and not (plan is not None and plan.skip_retrieval):
            return await run_crag(crag_state(query, hits), context)
        return await run_chat(chat_state(hits), context)

    async def _voice(
        self, query: QueryRequest, hits: list[Hit], on_activity: ActivityCallback | None
    ) -> ChatState:
        """The bounded fast path: no tools, no repair, no model verifier.

        One completion, after one attempt at a program when the question asks for a calculation.
        """
        state = chat_state(hits)
        if self.solver is not None:
            solved = await self.solver.answer(
                query, sources(state), remaining=time_remaining(), on_activity=on_activity
            )
            if solved is not None:
                state |= solved_update(state, solved)
        citations = state["citations"]
        content = state["content"]
        if citations and not content:
            async with activity(on_activity, "generation"):
                response = await self.provider.complete(
                    generation_messages(query, citations), tools=None
                )
                state["model"] = response.get("model") or self.provider.model
                calls = response.get("tool_calls") or []
                if not isinstance(calls, list):
                    raise ValueError("Provider returned invalid tool calls")
                if response.get("truncated"):
                    logger.warning("truncated_answer", profile="voice")
                elif not calls:
                    content = read_answer(response.get("content"), citations)
        async with activity(on_activity, "validation"):
            content, citations = validate_citations(content, citations)
            state["verification"] = self.verifier.check(
                content, citations, state["calculations"], question=query.question
            )
        _, plan = recall(query)
        state["refused"] = bool(
            plan is not None
            and plan.decision.route == "refuse_out_of_scope"
            and plan.skip_retrieval
            and not hits
        )
        state["content"], state["citations"] = content, citations
        return state

    async def _screen_response(
        self,
        content: str,
        citations: list[Citation],
        calculations: list[Calculation],
        verification: Verification | None,
        principal: Principal | None,
        request_id: str,
    ) -> tuple[str, list[Citation], Verification | None]:
        """Response egress over every text field that leaves: answer, citation titles and
        quotes, calculation operands and verification diagnostics.

        Runs after citation and numeric validation. ``redact`` rewrites the answer and the
        citations; anything that cannot be rewritten safely (``block`` mode, a calculation
        operand, a placeholder that outgrows a bound) withholds the whole answer, which
        becomes an ordinary abstention, so nothing unscreened is emitted.
        """
        pii = self.pii
        if not content or pii is None or not screens_responses(pii, self.settings):
            return content, citations, verification
        screen = OutboundScreen(pii)
        answer = screen.scan(content)
        screened = [screen.citation(citation) for citation in citations]
        # A full pass, not any(): every finding is counted in the audit record.
        operands = [screen.calculation(calculation) for calculation in calculations]
        if not screen.counts:
            return content, citations, verification
        blocked = (
            screen.blocked
            or any(operands)
            or any(citation is None for citation in screened)
            or len(answer.text) > MAX_ANSWER_CHARS
        )
        await record_pii(
            self.audit,
            pii,
            principal,
            screen.counts,
            blocked=blocked,
            boundary="response",
            request_id=request_id,
            doc_ids=[citation.document_id for citation in citations],
        )
        if blocked:
            return "", citations, verification
        if verification is not None and answer.total:
            # Diagnostics quote the draft: keep only spans still present after redaction,
            # so the verification block cannot re-disclose what the answer removed.
            kept = [n for n in verification.unsupported_numbers if n in answer.text]
            verification = verification.model_copy(update={"unsupported_numbers": kept})
        return answer.text, [c for c in screened if c is not None], verification
