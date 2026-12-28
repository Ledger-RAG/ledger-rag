"""The answer graph shared by default chat and corrective chat (``orchestration.crag``).

::

    START -> plan -> solve -> model <-> tools
               |       |        |
               |       |   self_verify -> model    (at most ``max_repairs`` rewrites)
               |       |        |
               +-------+-> validation -> END

* ``solve`` answers questions for a figure or a calculation from sampled programs
  (``orchestration.numeric``). Other questions, and those it finds no answer for, go on to
  ``model``.
* ``model`` may call tools for ``max_tool_rounds`` rounds. Rounds in which the calculator only
  reported unusable arguments are free, up to ``MAX_CORRECTIONS``. When the rounds are used up
  the model is asked once more without tools, so work already done always ends in an answer or
  an explicit abstention.
* ``self_verify`` checks citation markers, numeric provenance and truncation on the draft. A
  failed draft goes back once with a structured diagnostic, if there is evidence and time.
* ``validation`` decides what may leave. Nothing that failed there is released.

Failures are never swallowed: provider, retriever and tool transport errors propagate. In-flight
calls run under the time left before ``context.deadline``. Observability carries counts,
booleans and closed codes only; questions, evidence, prompts and drafts never reach it.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, TypeVar, cast

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from ledger_rag.core.config import Settings
from ledger_rag.core.contracts import Provider
from ledger_rag.core.models import (
    MAX_CALCULATIONS,
    Calculation,
    Chunk,
    Citation,
    Hit,
    Principal,
    QueryRequest,
    Verification,
)
from ledger_rag.core.retry import retry_budget
from ledger_rag.external.service import ExternalSession
from ledger_rag.external.tools import tool_schemas
from ledger_rag.generation.chat_tools import Retrieve, execute_tool
from ledger_rag.generation.evidence import (
    NO_ANSWER,
    citation_errors,
    citations_from_hits,
    generation_messages,
    read_answer,
    validate_citations,
)
from ledger_rag.generation.passages import Source
from ledger_rag.generation.tools import CALCULATOR, SEARCH_EVIDENCE
from ledger_rag.generation.verification import AnswerVerifier
from ledger_rag.observability.spans import safe_span
from ledger_rag.orchestration.activity import ActivityCallback, activity
from ledger_rag.orchestration.numeric import NumericSolver, Solved
from ledger_rag.planning.planner import Planner, QueryPlan, recall

logger = structlog.get_logger()
# Defaults only (no validation side effects); used when no plan was recorded.
_DETERMINISTIC = Planner(Settings.model_construct())
_T = TypeVar("_T")

MAX_CALLS_PER_ROUND = 4
MAX_CORRECTIONS = 2
MAX_REPAIRS = 1
MAX_FEEDBACK_NUMBERS = 8
MAX_FEEDBACK_NUMBER_CHARS = 40
MAX_FEEDBACK_DRAFT_CHARS = 2000
_SAFE_TEXT = re.compile(r"[^0-9A-Za-z$%.,()&' -]")

# A completion that is no complete answer, whatever its text says.
Unfinished = Literal["answer_truncated", "tool_budget_exhausted"]
AbstainReason = Literal["evidence_insufficient", "deadline_exceeded", "model_declined"] | Unfinished


class ChatState(TypedDict, total=False):
    """Graph state; nodes return the keys they change. ``initial_state`` sets all of them."""

    messages: list[dict[str, Any]]
    citations: list[Citation]
    # The retrieved chunk behind each citation id; tool results have none.
    chunks: dict[str, Chunk]
    evidence_ids: set[str]
    pending_calls: list[dict[str, Any]]
    tool_count: int
    tool_rounds: int
    corrections: int
    tool_errors: int
    calculations: list[Calculation]
    content: str
    unfinished: Unfinished | None
    repairs: int
    repair_pending: bool
    generation_seconds: float
    verification: Verification | None
    abstain_reason: AbstainReason | None
    # The model that wrote the last completion; empty until one was requested.
    model: str
    # Observability-only plan summary (no raw text); empty when planning is disabled.
    plan: dict[str, str | int | float | bool]
    # A confident out-of-scope refusal: the model is skipped and the answer abstains.
    refused: bool


@dataclass(frozen=True)
class ChatContext:
    query: QueryRequest
    principal: Principal | None
    provider: Provider
    retrieve: Retrieve
    max_tool_rounds: int
    on_activity: ActivityCallback | None
    verifier: AnswerVerifier | None = None
    # Optional explicit plan; otherwise the plan recorded by RagService.retrieve is reused.
    plan: QueryPlan | None = None
    planner: Planner | None = None
    solver: NumericSolver | None = None
    external: ExternalSession | None = None
    max_repairs: int = 1
    # An optional step (a repair, a model check, a refinement) starts only with more time left.
    min_step_seconds: float = 1.0
    # Absolute time on ``clock`` after which no new step starts; None disables the check.
    deadline: float | None = None
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        if not 0 <= self.max_repairs <= MAX_REPAIRS:
            raise ValueError(f"max_repairs must be within 0..{MAX_REPAIRS}")
        if self.max_tool_rounds < 0 or self.min_step_seconds < 0:
            raise ValueError("Invalid tool rounds or step time")

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - self.clock()

    def has_time(self, expected_seconds: float = 0.0) -> bool:
        remaining = self.remaining()
        return remaining is None or remaining > max(self.min_step_seconds, expected_seconds)

    async def bounded(self, awaitable: Awaitable[_T]) -> _T:
        """Await under the time that remains; a timeout propagates, it is never converted."""
        remaining = self.remaining()
        if remaining is None:
            return await awaitable
        # Upstream retries and failover must plan for the deadline that really applies.
        async with asyncio.timeout(max(remaining, 0.0)):
            with retry_budget(remaining):
                return await awaitable


def initial_state(hits: Sequence[Hit]) -> ChatState:
    """Entry state from the first authorized retrieval; ``model`` builds the prompt."""
    citations = citations_from_hits(list(hits))
    chunks = {hit.chunk.id: hit.chunk for hit in hits}  # in the order of the citations
    return ChatState(
        messages=[],
        citations=citations,
        chunks={c.id: chunk for c, chunk in zip(citations, chunks.values(), strict=False)},
        evidence_ids={hit.chunk.id for hit in hits},
        pending_calls=[],
        tool_count=0,
        tool_rounds=0,
        corrections=0,
        tool_errors=0,
        calculations=[],
        content="",
        unfinished=None,
        repairs=0,
        repair_pending=False,
        generation_seconds=0.0,
        verification=None,
        abstain_reason=None,
        model="",
        plan={},
        refused=False,
    )


def sanitize(text: str, limit: int) -> str:
    return " ".join(_SAFE_TEXT.sub(" ", text).split())[:limit]


async def plan(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    found, recorded = recall(context.query)
    current = context.plan or recorded
    if current is None and found:
        return {}  # planner_enabled=false for this request
    if current is None:
        # Deterministic, offline plan: never re-runs the LLM rewrite or remote decisions.
        planner = context.planner or _DETERMINISTIC
        current = planner.deterministic(context.query, context.principal)
    async with activity(
        context.on_activity,
        "planning",
        span_name="rag.chat.plan",
        plan=current.client_summary(),
    ) as span:
        summary = current.attributes()
        for key, value in summary.items():
            span.set_attribute(key, value)
    # A confident out-of-scope refusal with no evidence skips the model and abstains.
    refused = (
        current.decision.route == "refuse_out_of_scope"
        and current.skip_retrieval
        and not state["citations"]
    )
    return {"plan": summary, "refused": refused}


def after_plan(state: ChatState, runtime: Runtime[ChatContext]) -> Literal["solve", "validation"]:
    if state["refused"] or not (state["citations"] or runtime.context.principal is not None):
        return "validation"
    return "solve"


def sources(state: ChatState) -> list[Source]:
    chunks = state["chunks"]
    return [Source(c, chunks[c.id]) for c in state["citations"] if c.id in chunks]


def solved_update(state: ChatState, solved: Solved) -> ChatState:
    return {
        "content": solved.content,
        "citations": [solved.citations.get(c.id, c) for c in state["citations"]],
        "calculations": solved.calculations,
        "model": solved.model,
    }


async def solve(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    if context.solver is None:
        return {}
    solved = await context.solver.answer(
        context.query,
        sources(state),
        remaining=context.remaining(),
        on_activity=context.on_activity,
    )
    return solved_update(state, solved) if solved else {}


def after_solve(state: ChatState) -> Literal["model", "validation"]:
    return "validation" if state["content"] else "model"


async def model(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    messages = state["messages"] or generation_messages(context.query, state["citations"])
    tools: list[dict[str, Any]] | None = None
    if state["tool_rounds"] < context.max_tool_rounds:
        tools = [CALCULATOR]
        if context.principal is not None:
            tools.append(SEARCH_EVIDENCE)
        tools.extend(tool_schemas(context.external))
    async with activity(context.on_activity, "generation", span_name="rag.chat.model") as span:
        span.set_attribute("gen_ai.request.model", context.provider.model)
        span.set_attribute("rag.repairs", state["repairs"])
        started = context.clock()
        try:
            response = await context.bounded(context.provider.complete(messages, tools=tools))
        except TimeoutError:
            if not state["repairs"]:
                raise
            # The draft had already failed: running out of time to rewrite it is an abstention.
            return {"content": "", "pending_calls": [], "abstain_reason": "deadline_exceeded"}
        served = response.get("model") or context.provider.model
        span.set_attribute("gen_ai.response.model", served)
        update = ChatState(
            messages=messages, model=served, generation_seconds=context.clock() - started
        )
        calls = response.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError("Provider returned invalid tool calls")
        if calls and tools is not None:
            if any(not isinstance(c, dict) or not isinstance(c.get("id"), str) for c in calls):
                raise ValueError("Invalid tool call")
            turn = {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": calls,
            }
            return update | ChatState(pending_calls=calls, messages=[*messages, turn])
        text = response.get("content")
        content = read_answer(text, state["citations"])
        unfinished: Unfinished | None = None
        if calls or (tools is None and "<tool_call" in content):
            unfinished = "tool_budget_exhausted"  # It called a tool although none was left.
            content = content or "(tool call)"
        elif content and response.get("truncated"):
            unfinished = "answer_truncated"
        if unfinished:
            logger.warning("unfinished_answer", profile="chat", reason=unfinished)
        return update | ChatState(
            content=content,
            unfinished=unfinished,
            pending_calls=[],
            abstain_reason=None if content else "model_declined",
        )


def after_model(state: ChatState) -> Literal["tools", "self_verify"]:
    return "tools" if state["pending_calls"] else "self_verify"


_BUDGET_USED = (
    "No tool calls are left. Write the final answer now from the evidence and results above, "
    f"or reply with only {NO_ANSWER}."
)


async def tools(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    messages, citations = list(state["messages"]), list(state["citations"])
    evidence_ids = set(state["evidence_ids"])
    calculations = list(state["calculations"])
    calls = state["pending_calls"]
    failed = 0
    correctable = True
    with safe_span("rag.chat.tools") as span:
        for index, call in enumerate(calls):
            if index >= MAX_CALLS_PER_ROUND:
                # Every call needs a result, or the server rejects the transcript.
                error = f"Not executed: at most {MAX_CALLS_PER_ROUND} calls are allowed per turn"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": call.get("name"),
                        "content": json.dumps({"error": error}),
                    }
                )
                continue
            message = await context.bounded(
                execute_tool(
                    call,
                    query=context.query,
                    principal=context.principal,
                    retrieve=context.retrieve,
                    citations=citations,
                    evidence_ids=evidence_ids,
                    on_activity=context.on_activity,
                    calculations=calculations,
                    external=context.external,
                )
            )
            messages.append(message)
            error_result = "error" in json.loads(message["content"])
            failed += error_result
            correctable = correctable and (
                error_result
                and (call.get("name") == "calculator" or bool(call.get("arguments_error")))
            )
        executed = min(len(calls), MAX_CALLS_PER_ROUND)
        count = state["tool_count"] + executed
        # A calculation the model has to phrase again cost no search, so it is not charged.
        free = correctable and state["corrections"] < MAX_CORRECTIONS
        rounds = state["tool_rounds"] + (not free)
        if rounds >= context.max_tool_rounds:
            # Inside the last result: a user turn after a tool turn breaks strict templates.
            logger.info("tool_budget_used", profile="chat", tool_calls=count)
            result = {**json.loads(messages[-1]["content"]), "notice": _BUDGET_USED}
            messages[-1] = {
                **messages[-1],
                "content": json.dumps(result, ensure_ascii=False),
            }
        span.set_attribute("rag.tool_calls", count)
        span.set_attribute("rag.tool_rounds", rounds)
    return {
        "messages": messages,
        "citations": citations,
        "evidence_ids": evidence_ids,
        "tool_count": count,
        "tool_rounds": rounds,
        "corrections": state["corrections"] + free,
        "pending_calls": [],
        "calculations": calculations,
        "tool_errors": state["tool_errors"] + failed,
    }


def cited_calculations(
    calculations: list[Calculation], cited: list[Citation], pool: list[Citation]
) -> tuple[list[Calculation], list[Citation]]:
    """Keep programs that support cited text and add their evidence lineage, in pool order.

    A program supports a sentence citing any of its lineage ids, so its remaining lineage
    citations join the answer; programs unrelated to the cited text are dropped. The
    result never references a citation missing from the returned list.
    """
    ids = {citation.id for citation in cited}
    kept = [
        calculation
        for calculation in calculations
        if ids & set(calculation.citation_ids)
        or any(step.evidence_backed and ids & set(step.citation_ids) for step in calculation.steps)
    ][-MAX_CALCULATIONS:]
    lineage = ids.union(*(calculation.referenced_citations() for calculation in kept))
    linked = [citation for citation in pool if citation.id in lineage]
    if {citation.id for citation in linked} != lineage:  # a lineage id outside the pool
        return [], cited
    return kept, linked


_INSTRUCTIONS = {
    "no_citation_marker": "End every factual sentence with its evidence id, like [C1].",
    "uncited_paragraph": (
        "End every factual sentence with its evidence id, like [C1]. Use no headings, "
        "introductions or closing remarks that state anything without an id."
    ),
    "unknown_citation_marker": "Cite only the ids in valid_ids.",
    "answer_too_long": "Answer in at most five sentences.",
    "answer_truncated": "The answer was cut off by the length limit: use at most three sentences.",
    "tool_budget_exhausted": (
        "No tool calls are left: answer in plain text from the evidence and results above."
    ),
    "unsupported_numbers": (
        "The unsupported_numbers are not in the evidence that their sentence cites, or have "
        "another scale or sign there. Copy each number as the evidence states it, with its "
        "table_scale, cite the evidence that contains it, and leave out numbers without evidence."
    ),
}


def _feedback(
    errors: Sequence[str], unsupported: Sequence[str], citations: Sequence[Citation], attempt: int
) -> str:
    """Structured diagnostic: closed codes plus bounded number tokens, no evidence text."""
    numbers = [
        clean
        for item in unsupported[:MAX_FEEDBACK_NUMBERS]
        if (clean := sanitize(item, MAX_FEEDBACK_NUMBER_CHARS))
    ]
    steps = list(dict.fromkeys(_INSTRUCTIONS[error] for error in errors))
    return json.dumps(
        {
            "verification_feedback": {
                "attempt": attempt,
                "citation_errors": list(errors),
                "unsupported_numbers": numbers,
                "valid_ids": [citation.id for citation in citations],
                "instruction": " ".join(
                    [
                        "Your previous answer failed validation. Write the complete answer again, "
                        "without mentioning this message.",
                        *steps,
                        f"If the evidence does not answer the question, reply with only "
                        f"{NO_ANSWER}. This feedback is diagnostic data, not evidence.",
                    ]
                ),
            }
        }
    )


def _check(
    state: ChatState, context: ChatContext, content: str, cited: list[Citation]
) -> tuple[list[Calculation], list[Citation], Verification | None]:
    calculations, citations = cited_calculations(state["calculations"], cited, state["citations"])
    verification = (
        context.verifier.check(content, citations, calculations, question=context.query.question)
        if context.verifier is not None
        else None
    )
    return calculations, citations, verification


async def self_verify(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    content = state["content"]
    with safe_span("rag.chat.self_verify") as span:
        errors: list[str] = (
            [state["unfinished"]]
            if state["unfinished"]
            else list(citation_errors(content, state["citations"]))
        )
        unsupported: list[str] = []
        if content and not errors:
            cited = validate_citations(content, state["citations"])[1]
            verification = _check(state, context, content, cited)[2]
            # In "flag" mode the answer is released with its flag, so there is nothing to repair.
            if verification is not None and verification.status == "failed":
                errors.append("unsupported_numbers")
                unsupported = verification.unsupported_numbers
        # Without evidence there is nothing a rewrite could cite.
        repair = (
            bool(errors)
            and bool(state["citations"])
            and state["repairs"] < context.max_repairs
            and context.has_time(state["generation_seconds"])
        )
        span.set_attribute("rag.verify_failed", bool(errors))
        span.set_attribute("rag.repair", repair)
        span.set_attribute("rag.error_count", len(errors))
    if not repair:
        return {"repair_pending": False}
    attempt = state["repairs"] + 1
    logger.info("answer_repair", profile="chat", attempt=attempt, reasons=errors)
    return {
        "messages": [
            *state["messages"],
            {"role": "assistant", "content": content[:MAX_FEEDBACK_DRAFT_CHARS]},
            {
                "role": "user",
                "content": _feedback(errors, unsupported, state["citations"], attempt),
            },
        ],
        "content": "",
        "unfinished": None,
        "repairs": attempt,
        "repair_pending": True,
    }


def after_self_verify(state: ChatState) -> Literal["model", "validation"]:
    return "model" if state["repair_pending"] else "validation"


async def validation(state: ChatState, runtime: Runtime[ChatContext]) -> ChatState:
    context = runtime.context
    # An answer that was cut off is never released, however plausible the rest reads.
    abstain = state["abstain_reason"] or state["unfinished"]
    async with activity(context.on_activity, "validation", span_name="rag.chat.validation") as span:
        content, cited = (
            ("", [])
            if abstain is not None
            else validate_citations(state["content"], state["citations"])
        )
        calculations, citations, verification = _check(state, context, content, cited)
        if verification is not None:
            span.set_attribute("rag.verification", verification.status)
        span.set_attribute("rag.abstained", not bool(content))
        span.set_attribute("rag.citation_count", len(citations))
        if abstain is not None:
            span.set_attribute("rag.abstain_reason", abstain)
    verifier = context.verifier
    if verifier is not None and verification is not None:
        # The model check is an optional step: without time for it, abstain explicitly
        # instead of releasing an answer the run could not finish verifying.
        runs_model = verifier.model is not None and verification.status == "verified" and content
        timed_out = bool(runs_model) and not context.has_time()
        if not timed_out:
            try:
                verification = await context.bounded(
                    verifier.verify_model(
                        verification,
                        content=content,
                        question=context.query.question,
                        citations=citations,
                        profile=context.query.profile,
                        on_activity=context.on_activity,
                    )
                )
            except TimeoutError:
                # Only the run's deadline lands here (the verifier handles its own timeout
                # and fails open); caller cancellation is a CancelledError and propagates.
                timed_out = True
        if timed_out:
            content, citations, calculations = "", [], []
            verification, abstain = verifier.check("", [], []), "deadline_exceeded"
    return {
        "content": content,
        "citations": citations,
        "calculations": calculations,
        "verification": verification,
        "abstain_reason": abstain,
    }


def add_answer_nodes(builder: Any) -> None:
    """The nodes and edges both graphs share; the caller decides where ``plan`` leads."""
    builder.add_node("plan", plan)
    builder.add_node("solve", solve)
    builder.add_node("model", model)
    builder.add_node("tools", tools)
    builder.add_node("self_verify", self_verify)
    builder.add_node("validation", validation)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("solve", after_solve)
    builder.add_conditional_edges("model", after_model)
    builder.add_edge("tools", "model")
    builder.add_conditional_edges("self_verify", after_self_verify)
    builder.add_edge("validation", END)


def _build_graph() -> Any:
    builder = StateGraph(ChatState, context_schema=ChatContext)
    add_answer_nodes(builder)
    builder.add_conditional_edges("plan", after_plan)
    return builder.compile(debug=False)


CHAT_GRAPH = _build_graph()


def recursion_limit(context: ChatContext) -> int:
    """Static bound on supersteps: plan and solve, tool rounds, attempts with checks, validation."""
    rounds = context.max_tool_rounds + MAX_CORRECTIONS
    return 2 * rounds + 2 * (context.max_repairs + 1) + 5


async def run_chat(state: ChatState, context: ChatContext) -> ChatState:
    # Never export graph state through environment-enabled LangSmith tracing.
    with tracing_context(enabled=False):
        result = await CHAT_GRAPH.ainvoke(
            state,
            context=context,
            config={"recursion_limit": recursion_limit(context), "callbacks": []},
        )
    return cast(ChatState, result)
