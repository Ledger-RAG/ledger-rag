import asyncio
import json
from datetime import date
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document, Hit, Principal, QueryRequest
from ledger_rag.generation.evidence import citation_errors
from ledger_rag.generation.providers import ProviderError
from ledger_rag.generation.verification import AnswerVerifier
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.observability import spans
from ledger_rag.orchestration.chat import CHAT_GRAPH
from ledger_rag.orchestration.crag import (
    CRAG_GRAPH,
    CragConfig,
    CragContext,
    CragError,
    Grade,
    GraderVerdict,
    InvalidVerdict,
    ProviderEvidenceGrader,
    build_refined_question,
    grade_deterministic,
    initial_state,
    run_crag,
)
from ledger_rag.retrieval.memory import authorized
from tests.unit.test_core import FakeProvider

SECRET = "CONFIDENTIAL-MARKER-7731"


def make_hit(text: str, doc_id: str = "ACME/2024/page_1.pdf", **update: Any) -> Hit:
    document = Document(
        id=doc_id,
        tenant_id="demo",
        title="ACME annual report 2024",
        text=text,
        source=f"urn:test:{doc_id}",
        published_at=date(2025, 2, 1),
    )
    chunk = chunk_document(document)[0].model_copy(update=update)
    return Hit(chunk=chunk, score=1.0)


REVENUE = "ACME revenue was USD 120 million in 2024."
MARGIN = "ACME operating margin was 15 percent in 2024."


class Recorder:
    """A retrieve callable that records every (query, principal) and serves canned hits."""

    def __init__(self, *batches: list[Hit]) -> None:
        self.batches = list(batches)
        self.calls: list[tuple[QueryRequest, Principal]] = []

    async def __call__(self, query: QueryRequest, principal: Principal) -> tuple[list[Hit], float]:
        self.calls.append((query, principal))
        return (self.batches.pop(0) if self.batches else []), 0.0


def context(
    provider: FakeProvider,
    retrieve: Recorder,
    principal: Principal | None,
    query: QueryRequest,
    settings: Settings,
    **overrides: Any,
) -> CragContext:
    values: dict[str, Any] = {
        "query": query,
        "principal": principal,
        "provider": provider,
        "retrieve": retrieve,
        "max_tool_rounds": 3,
        "on_activity": None,
        "verifier": AnswerVerifier(settings),
    }
    values.update(overrides)
    return CragContext(**values)


@pytest.fixture
def query() -> QueryRequest:
    return QueryRequest(question="What was ACME revenue in 2024?", as_of=date(2025, 6, 1))


@pytest.fixture
def span_exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(spans, "tracer", provider.get_tracer("test-crag"))
    return exporter


def test_config_bounds_are_hard_limits(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    CragConfig(max_retrieval_refinements=2)
    for kwargs in (
        {"max_retrieval_refinements": 3},
        {"max_retrieval_refinements": -1},
        {"min_coverage": 0.0},
    ):
        with pytest.raises(ValueError):
            CragConfig(**kwargs)
    for bounds in ({"max_repairs": 2}, {"max_repairs": -1}, {"min_step_seconds": -1.0}):
        with pytest.raises(ValueError):
            context(FakeProvider([]), Recorder(), principal, query, settings, **bounds)


def test_deterministic_grade_scores_entities_periods_and_numbers() -> None:
    from ledger_rag.generation.evidence import citations_from_hits

    full = citations_from_hits([make_hit(REVENUE)])
    grade = grade_deterministic("What was ACME revenue in 2024?", full, min_coverage=0.75)
    assert grade.sufficient and grade.coverage == 1.0
    wrong_year = grade_deterministic("What was ACME revenue in 2023?", full, min_coverage=0.75)
    assert not wrong_year.sufficient and wrong_year.missing_periods == ("2023",)
    no_number = citations_from_hits([make_hit("ACME revenue grew strongly in 2024 on demand.")])
    grade = grade_deterministic("What was ACME revenue in 2024?", no_number, min_coverage=0.9)
    assert grade.numbers == 0.0 and grade.missing_metrics == ("revenue",)
    assert grade_deterministic("anything", [], min_coverage=0.5) == Grade(False, 0.0)


def test_refined_question_is_targeted_and_never_repeats() -> None:
    grade = Grade(False, 0.3, missing_periods=("2023",), missing_metrics=("revenue",))
    refined = build_refined_question("What was ACME revenue in 2023?", grade, ["x"])
    assert refined is not None and "revenue" in refined and "2023" in refined
    assert build_refined_question("q", grade, [refined]) is None


def test_citation_error_codes() -> None:
    from ledger_rag.generation.evidence import citations_from_hits

    cites = citations_from_hits([make_hit(REVENUE)])
    assert citation_errors("Revenue was 120.", cites) == ["no_citation_marker"]
    assert citation_errors("Revenue was 120 [C9].", cites) == ["unknown_citation_marker"]
    assert citation_errors("Cited [C1].\n\nUncited.", cites) == ["uncited_paragraph"]
    assert citation_errors("Revenue was USD 120 million [C1].", cites) == []
    assert citation_errors("", cites) == []


async def test_sufficient_evidence_skips_refinement(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    retrieve = Recorder()
    provider = FakeProvider([{"content": "Revenue was USD 120 million [C1]."}])
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(provider, retrieve, principal, query, settings),
    )
    assert state["content"] == "Revenue was USD 120 million [C1]."
    assert retrieve.calls == [] and state["retrieval_rounds"] == 0
    assert state["abstain_reason"] is None
    assert state["verification"] is not None and state["verification"].status == "verified"


async def test_insufficient_evidence_refines_with_same_principal_and_filters(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    principal = principal.model_copy(update={"groups": ["analysts"]})
    retrieve = Recorder([make_hit(REVENUE, "ACME/2024/page_2.pdf")])
    provider = FakeProvider([{"content": "Revenue was USD 120 million [C2]."}])
    seed = make_hit("ACME business overview without figures.")
    state = await run_crag(
        initial_state(query, [seed]),
        context(provider, retrieve, principal, query, settings),
    )
    assert state["retrieval_rounds"] == 1
    ((sent_query, sent_principal),) = retrieve.calls
    assert sent_principal is principal or sent_principal == principal
    assert sent_query.as_of == query.as_of and sent_query.top_k == query.top_k
    assert sent_query.profile == query.profile and sent_query.history == query.history
    assert sent_query.question != query.question and "revenue" in sent_query.question
    assert state["content"] == "Revenue was USD 120 million [C2]."
    assert [c.id for c in state["citations"]] == ["C2"]


async def test_refinement_budget_is_enforced_then_abstains(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    junk = [[make_hit(f"Unrelated note number {i}.", f"ACME/2024/page_{i}.pdf")] for i in range(5)]
    retrieve = Recorder(*junk)
    provider = FakeProvider([])  # any model call would raise IndexError
    config = CragConfig(max_retrieval_refinements=2)
    graded: list[str] = []

    class Refiner:
        async def refine(self, question: str, grade: Grade) -> str:
            graded.append(question)
            return f"ACME revenue 2024 try {len(graded)}"

    state = await run_crag(
        initial_state(query, [make_hit("Nothing useful.")]),
        context(provider, retrieve, principal, query, settings, config=config, refiner=Refiner()),
    )
    assert len(retrieve.calls) == 2 and state["retrieval_rounds"] == 2
    assert state["abstain_reason"] == "evidence_insufficient"
    assert state["content"] == "" and state["citations"] == []
    assert provider.messages == []


async def test_zero_refinements_abstains_without_retrieval(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    retrieve = Recorder()
    state = await run_crag(
        initial_state(query, [make_hit("Nothing useful.")]),
        context(
            FakeProvider([]),
            retrieve,
            principal,
            query,
            settings,
            config=CragConfig(max_retrieval_refinements=0),
        ),
    )
    assert retrieve.calls == [] and state["abstain_reason"] == "evidence_insufficient"


async def test_unauthenticated_context_never_refines(
    settings: Settings, query: QueryRequest
) -> None:
    retrieve = Recorder()
    state = await run_crag(
        initial_state(query, []), context(FakeProvider([]), retrieve, None, query, settings)
    )
    assert retrieve.calls == [] and state["abstain_reason"] == "evidence_insufficient"


async def test_refinement_rejects_unauthorized_retrieval_results(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    leaked = make_hit(REVENUE, "ACME/2024/page_9.pdf", allowed_groups=["finance"])
    assert not authorized(leaked.chunk, principal, query)
    for bad in (
        leaked,
        make_hit(REVENUE, "ACME/2024/page_8.pdf", tenant_id="rival"),
        make_hit(REVENUE, "ACME/2024/page_7.pdf", published_at=date(2026, 1, 1)),
    ):
        with pytest.raises(CragError, match="unauthorized"):
            await run_crag(
                initial_state(query, [make_hit("Nothing useful.")]),
                context(FakeProvider([]), Recorder([bad]), principal, query, settings),
            )


async def test_retriever_failure_propagates(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    async def failing(query: QueryRequest, principal: Principal) -> tuple[list[Hit], float]:
        raise RuntimeError("index down")

    with pytest.raises(RuntimeError, match="index down"):
        await run_crag(
            initial_state(query, [make_hit("Nothing useful.")]),
            context(FakeProvider([]), failing, principal, query, settings),  # type: ignore[arg-type]
        )


async def test_llm_grader_can_rescue_but_not_overrule(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    calls: list[list[str]] = []

    class Grader:
        async def grade(self, question: str, contexts: Any) -> GraderVerdict:
            calls.append(list(contexts))
            return GraderVerdict(sufficient=True)

    retrieve = Recorder()
    thin = make_hit("The 2024 sales figure appears below.")
    state = await run_crag(
        initial_state(query, [thin]),
        context(
            FakeProvider([{"content": "Sales are shown [C1]."}]),
            retrieve,
            principal,
            query,
            settings,
            grader=Grader(),
        ),
    )
    assert len(calls) == 1 and retrieve.calls == [] and state["grade"] is not None
    assert state["grade"].llm_graded and state["content"] == "Sales are shown [C1]."
    # A sufficient deterministic grade never consults the grader.
    calls.clear()
    await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(
            FakeProvider([{"content": "Revenue was USD 120 million [C1]."}]),
            retrieve,
            principal,
            query,
            settings,
            grader=Grader(),
        ),
    )
    assert calls == []


@pytest.mark.parametrize(
    "content",
    [
        '{"sufficient": false, "missing": ["FY2023 revenue", "<b>x</b>"]}',
        '```json\n{"sufficient": false, "missing": ["FY2023 revenue", "<b>x</b>"]}\n```',
        'Here is my verdict: {"sufficient": "false", "missing": ["FY2023 revenue", "<b>x</b>"]} ok',
        '{"missing": ["FY2023 revenue", "<b>x</b>"], "sufficient": "No"}',
    ],
)
async def test_provider_grader_reads_common_verdict_shapes(content: str) -> None:
    verdict = await ProviderEvidenceGrader(FakeProvider([{"content": content}])).grade("q", ["e"])
    assert not verdict.sufficient and verdict.missing == ("FY2023 revenue", "b x b")


@pytest.mark.parametrize(
    "content", ["not json", '{"sufficient": "maybe"}', '{"missing": []}', "[]", "{", None]
)
async def test_unreadable_grader_verdict_keeps_the_deterministic_grade(
    settings: Settings,
    principal: Principal,
    query: QueryRequest,
    span_exporter: InMemorySpanExporter,
    content: str | None,
) -> None:
    with pytest.raises(InvalidVerdict):
        await ProviderEvidenceGrader(FakeProvider([{"content": content}])).grade("q", [])
    state = await run_crag(
        initial_state(query, [make_hit("Nothing useful.")]),
        context(
            FakeProvider([]),
            Recorder(),
            principal,
            query,
            settings,
            grader=ProviderEvidenceGrader(FakeProvider([{"content": content}] * 2)),
            config=CragConfig(max_retrieval_refinements=0),
        ),
    )
    assert state["abstain_reason"] == "evidence_insufficient"
    assert state["grade"] is not None and not state["grade"].llm_graded
    [grade] = [s for s in span_exporter.get_finished_spans() if s.name == "rag.crag.grade"]
    assert (grade.attributes or {})["rag.crag.grader_invalid"] is True


async def test_grader_transport_failure_propagates(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    class Down(FakeProvider):
        async def complete(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise ProviderError("LLM endpoint transport failure", kind="unavailable")

    with pytest.raises(ProviderError):
        await run_crag(
            initial_state(query, [make_hit("Nothing useful.")]),
            context(
                FakeProvider([]),
                Recorder(),
                principal,
                query,
                settings,
                grader=ProviderEvidenceGrader(Down([])),
            ),
        )


async def test_single_self_repair_with_sanitized_feedback(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    hit = make_hit(REVENUE + f" {SECRET}")
    provider = FakeProvider(
        [
            {"content": "Revenue was USD 999 million [C1]."},
            {"content": "Revenue was USD 120 million [C1]."},
        ]
    )
    state = await run_crag(
        initial_state(query, [hit]), context(provider, Recorder(), principal, query, settings)
    )
    assert state["repairs"] == 1
    assert state["content"] == "Revenue was USD 120 million [C1]."
    assert state["verification"] is not None and state["verification"].status == "verified"
    feedback = json.loads(provider.messages[1][-1]["content"])["verification_feedback"]
    assert feedback["attempt"] == 1 and feedback["citation_errors"] == ["unsupported_numbers"]
    assert feedback["unsupported_numbers"] and feedback["valid_ids"] == ["C1"]
    assert SECRET not in json.dumps(feedback)


async def test_repair_budget_is_one_then_verification_fails(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    provider = FakeProvider(
        [
            {"content": "Revenue was USD 999 million [C1]."},
            {"content": "Revenue was USD 888 million [C1]."},
        ]
    )
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(provider, Recorder(), principal, query, settings),
    )
    assert state["repairs"] == 1 and len(provider.messages) == 2
    # The draft stays flagged; RagService's AbstentionPolicy turns "failed" into an abstention.
    assert state["verification"] is not None and state["verification"].status == "failed"


async def test_citation_failure_repairs_then_validates(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    provider = FakeProvider(
        [
            {"content": "Revenue was USD 120 million."},
            {"content": "Revenue was USD 120 million [C1]."},
        ]
    )
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(provider, Recorder(), principal, query, settings),
    )
    feedback = json.loads(provider.messages[1][-1]["content"])["verification_feedback"]
    assert feedback["citation_errors"] == ["no_citation_marker"]
    assert state["content"] == "Revenue was USD 120 million [C1]." and state["repairs"] == 1


async def test_repairs_can_be_disabled(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    provider = FakeProvider([{"content": "Revenue was USD 120 million."}])
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(
            provider,
            Recorder(),
            principal,
            query,
            settings,
            max_repairs=0,
        ),
    )
    assert state["repairs"] == 0 and state["content"] == ""


async def test_tool_calls_run_inside_the_graph(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    extra = make_hit(MARGIN, "ACME/2024/page_3.pdf")
    retrieve = Recorder([extra])
    provider = FakeProvider(
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "search_evidence",
                        "arguments": {"question": "operating margin"},
                    }
                ],
            },
            {"content": "Revenue was USD 120 million [C1]. Operating margin was 15 percent [C2]."},
        ]
    )
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(provider, retrieve, principal, query, settings),
    )
    assert state["tool_count"] == 1 and len(state["citations"]) == 2
    ((sent, who),) = retrieve.calls
    assert who == principal and sent.as_of == query.as_of


async def test_deadline_stops_optional_work_and_abstains_explicitly(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    now = [100.0]
    retrieve = Recorder()
    state = await run_crag(
        initial_state(query, [make_hit("Nothing useful.")]),
        context(
            FakeProvider([]),
            retrieve,
            principal,
            query,
            settings,
            deadline=100.5,
            clock=lambda: now[0],
        ),
    )
    assert retrieve.calls == [] and state["abstain_reason"] == "deadline_exceeded"
    assert state["content"] == ""


async def test_timeout_propagates_instead_of_falling_back(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:
    import asyncio

    class Slow(FakeProvider):
        async def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
        ) -> dict[str, Any]:
            await asyncio.sleep(5)
            return {"content": "late [C1]"}

    import time

    with pytest.raises(TimeoutError):
        await run_crag(
            initial_state(query, [make_hit(REVENUE)]),
            context(
                Slow([]),
                Recorder(),
                principal,
                query,
                settings,
                deadline=time.monotonic() + 0.05,
                min_step_seconds=0.0,
            ),
        )


async def test_observability_never_contains_text(
    settings: Settings,
    principal: Principal,
    query: QueryRequest,
    span_exporter: InMemorySpanExporter,
) -> None:
    retrieve = Recorder([make_hit(REVENUE + f" {SECRET}", "ACME/2024/page_2.pdf")])
    provider = FakeProvider(
        [{"content": "Revenue was USD 999 million [C2]."}, {"content": f"{SECRET} [C2]"}]
    )
    activities: list[Any] = []

    async def record(activity: Any) -> None:
        activities.append(activity)

    await run_crag(
        initial_state(query, [make_hit("Nothing useful.")]),
        context(provider, retrieve, principal, query, settings, on_activity=record),
    )
    names = {span.name for span in span_exporter.get_finished_spans()}
    assert {"rag.crag.grade", "rag.crag.refine", "rag.chat.self_verify"} <= names
    dumped = json.dumps(
        [dict(span.attributes or {}) for span in span_exporter.get_finished_spans()], default=str
    )
    assert SECRET not in dumped and query.question not in dumped
    assert "999" not in dumped
    # Grading and refining surface as wire-valid planning activities (no new contract kind),
    # carrying only the fixed label: never evidence, questions or plan text.
    assert {a.stage for a in activities} <= {"planning", "generation", "validation"}
    planning = [a for a in activities if a.stage == "planning"]
    assert [a.status for a in planning[:2]] == ["started", "completed"]
    assert planning[1].plan is not None  # the plan node; its summary holds closed values only
    assert len(planning) >= 6 and all(a.plan is None for a in planning[2:])
    assert {a.label for a in planning} == {"Planning query"}
    assert SECRET not in json.dumps([a.model_dump(mode="json") for a in activities])


def test_graph_shape() -> None:
    graph = CRAG_GRAPH.get_graph()
    corrective = {"grade_evidence", "refine_query"}
    answering = set(CHAT_GRAPH.get_graph().nodes)
    assert set(graph.nodes) == answering | corrective
    # One implementation: the answering nodes are the same functions, not copies.
    for name in ("plan", "model", "tools", "self_verify", "validation"):
        chat_node, crag_node = CHAT_GRAPH.nodes[name], CRAG_GRAPH.nodes[name]
        assert chat_node.bound.afunc is crag_node.bound.afunc


async def test_uninformative_question_consults_grader_and_deadline_abstains_before_generate(
    settings: Settings, principal: Principal
) -> None:
    query = QueryRequest(question="Tell me how the company is doing")
    verdicts = [GraderVerdict(sufficient=False)]

    class Grader:
        async def grade(self, question: str, contexts: Any) -> GraderVerdict:
            return verdicts[0]

    seed = make_hit("The cafeteria serves lunch daily.")
    state = await run_crag(
        initial_state(query, [seed]),
        context(
            FakeProvider([]),
            Recorder(),
            principal,
            query,
            settings,
            grader=Grader(),
            config=CragConfig(max_retrieval_refinements=0),
        ),
    )
    assert state["abstain_reason"] == "evidence_insufficient"
    # A sufficient grade after the deadline abstains instead of raising in generate.
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(
            FakeProvider([]),
            Recorder(),
            principal,
            QueryRequest(question="What was ACME revenue in 2024?"),
            settings,
            deadline=0.1,
            clock=lambda: 0.0,
        ),
    )
    assert state["abstain_reason"] == "deadline_exceeded" and state["content"] == ""


class SlowGroundedness:
    """A groundedness model whose call outlives any deadline; records its fate."""

    name = "slow"

    def __init__(self) -> None:
        self.started = False
        self.cancelled = False
        self.entered = asyncio.Event()

    async def verify(self, *, question: str, contexts: list[str], answer: str) -> Any:
        self.started = True
        self.entered.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def close(self) -> None:
        pass


async def test_overlong_final_verifier_abstains_at_the_deadline(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:  # E6
    import time

    model = SlowGroundedness()
    verifier = AnswerVerifier(settings.model_copy(update={"verification_mode": "enforce"}), model)
    started = time.monotonic()
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(
            FakeProvider([{"content": "Revenue was USD 120 million [C1]."}]),
            Recorder(),
            principal,
            query,
            settings,
            verifier=verifier,
            deadline=time.monotonic() + 0.3,
            min_step_seconds=0.0,
        ),
    )
    assert time.monotonic() - started < 5
    assert model.started and model.cancelled
    assert state["abstain_reason"] == "deadline_exceeded"
    assert state["content"] == "" and state["citations"] == []
    assert state["verification"] is not None and state["verification"].status == "skipped"


async def test_exhausted_budget_before_validation_skips_the_model_verifier(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:  # E6
    now = [100.0]

    class Slowpoke(FakeProvider):
        async def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
        ) -> dict[str, Any]:
            result = await super().complete(messages, tools)
            now[0] = 200.0  # generation consumed the whole budget
            return result

    model = SlowGroundedness()
    state = await run_crag(
        initial_state(query, [make_hit(REVENUE)]),
        context(
            Slowpoke([{"content": "Revenue was USD 120 million [C1]."}]),
            Recorder(),
            principal,
            query,
            settings,
            verifier=AnswerVerifier(
                settings.model_copy(update={"verification_mode": "enforce"}), model
            ),
            deadline=150.0,
            clock=lambda: now[0],
        ),
    )
    assert not model.started
    assert state["abstain_reason"] == "deadline_exceeded" and state["content"] == ""


async def test_cancellation_during_final_verification_propagates(
    settings: Settings, principal: Principal, query: QueryRequest
) -> None:  # E6
    import asyncio
    import time

    model = SlowGroundedness()
    task = asyncio.create_task(
        run_crag(
            initial_state(query, [make_hit(REVENUE)]),
            context(
                FakeProvider([{"content": "Revenue was USD 120 million [C1]."}]),
                Recorder(),
                principal,
                query,
                settings,
                verifier=AnswerVerifier(
                    settings.model_copy(
                        update={
                            "verification_mode": "enforce",
                            "groundedness_verifier_timeout_seconds": 20.0,
                        }
                    ),
                    model,
                ),
                deadline=time.monotonic() + 60,
            ),
        )
    )
    await asyncio.wait_for(model.entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert model.cancelled
