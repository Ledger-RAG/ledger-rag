"""The product benchmark end to end, with a replaying model over a synthetic dataset."""

import json
from argparse import Namespace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from ledger_rag.core.models import Document
from ledger_rag.evaluation.benchmarks import service
from ledger_rag.generation.providers import OpenAIProvider, ProviderError, make_provider
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.orchestration.numeric import SERVED_PROMPT
from ledger_rag.retrieval.qdrant import QdrantRetriever

TABLES = {
    "quillon": "| ($ in millions) | 2023 | 2022 |\n|---|---|---|\n"
    "| Net sales | 4,820 | 4,310 |\n| Gross margin | 38.5% | 36.0% |",
    "marrow": "| (in thousands) | 2023 | 2022 |\n|---|---|---|\n"
    "| Freight revenue | 77,400 | 70,100 |",
}
COMPANIES = {"quillon": "Quillon Foods", "marrow": "Marrow Freight"}
# question, context, program_answer, original_answer, ledger reply, raw answer
QUESTIONS = {
    "What were Quillon Foods net sales in 2023, in millions?": (
        "quillon",
        "4820.0",
        "4820",
        "Net sales were $4,820 million in 2023 [C1].",
        "4,820 million",
    ),
    "What was Quillon Foods gross margin in 2023?": (
        "quillon",
        "0.385",
        "38.5%",
        "Gross margin was 38.5% in 2023 [C1].",
        "38.5%",
    ),
    "By how much did Quillon Foods net sales rise in 2023, in millions?": (
        "quillon",
        "510.0",
        "510",
        "Net sales rose by $510 million [C1].",
        "$510 million",
    ),
    "What was Marrow Freight's freight revenue in 2023?": (
        "marrow",
        "77400000.0",
        "$77.4 million",
        "Freight revenue was $77.4 million in 2023 [C1].",
        "$77.4 million",
    ),
}
CHANGE = "By how much did Quillon Foods net sales rise in 2023, in millions?"


def rows() -> list[dict[str, Any]]:
    return [
        {
            "id": f"q{number}",
            "context_id": context,
            "question": question,
            "program_answer": program,
            "original_answer": original,
            "context": TABLES[context],
            "company_name": COMPANIES[context],
            "report_year": "2023",
            "page_number": "4",
        }
        for number, (question, (context, program, original, _, _)) in enumerate(QUESTIONS.items())
    ]


class Replay:
    """A model that knows every answer; ``failing`` questions meet an outage."""

    model = "replay"

    def __init__(self, *, failing: str = "", ledger_failing: str = "", solves: bool = True) -> None:
        self.solves = solves
        self.failing, self.ledger_failing = failing, ledger_failing
        self.raw_evidence: dict[str, str] = {}
        self.calls = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        system, user = messages[0]["content"], messages[1]["content"]
        if system == SERVED_PROMPT:
            if self.solves and CHANGE in user:
                return {"content": "FACTS:\n- net sales\nPROGRAM: 4820 - 4310"}
            return {"content": "NO_ANSWER"}
        if system == service.RAW_PROMPT:
            evidence, question = user.rsplit("\n\nQuestion: ", 1)
            self.raw_evidence[question] = evidence
            if question == self.failing:
                raise ProviderError("down", kind="unavailable")
            return {"content": f"ANSWER: {QUESTIONS[question][4]}"}
        payload = json.loads(user)
        question = payload["question"]
        if question in {self.failing, self.ledger_failing}:
            raise ProviderError("down", kind="unavailable")
        if question == CHANGE and not any(m["role"] == "tool" for m in messages):
            cited = next(e["id"] for e in payload["evidence"] if "4,820" in e["text"])
            args = [{"citation_id": cited, "quote": quote} for quote in ("4,820", "4,310")]
            step = {"op": "subtract", "args": args}
            call = {"id": "call-1", "name": "calculator", "arguments": {"steps": [step]}}
            return {"content": "", "tool_calls": [call]}
        return {"content": QUESTIONS[question][3], "tool_calls": []}

    async def close(self) -> None:
        return None


@pytest.fixture
def workload(tmp_path: Path) -> service.Workload:
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows()))
    return service.t2_workload(path, "t2-ragbench-finqa", "dev", "0" * 64)


def arguments(tmp_path: Path, *extra: str) -> Namespace:
    output = str(tmp_path / "report.json")
    return service.parse_args(["--dataset", "t2-ragbench-finqa", "--output", output, *extra])


@pytest.mark.parametrize("setting", ["oracle", "retrieved"])
async def test_a_perfect_model_scores_full_marks_in_both_arms(
    tmp_path: Path, workload: service.Workload, setting: str
) -> None:
    provider = Replay()
    args = arguments(tmp_path, "--setting", setting)
    result = await service.run(args, workload, provider=provider)

    assert result["failed_questions"] == 0 and service.exit_code(result) == 0
    for name in service.ARMS:
        metrics = result["arms"][name]["metrics"]
        assert metrics["accuracy"]["mean"] == 1.0
        assert metrics["wrong_answer"]["mean"] == 0.0
        assert metrics["abstention"]["mean"] == 0.0
        assert result["perfect_answer_bound"][name]["tolerant"] == 1.0
        assert result["arms"][name]["latency"]["p95_ms"] >= 0
    assert result["ledger_minus_raw"]["accuracy"]["delta"] == 0.0
    ledger = result["arms"]["ledger"]
    assert ledger["metrics"]["citation_precision"]["mean"] == 1.0
    assert ledger["figure_sources"] == {"calculation": 1, "text": 3}
    assert result["arms"]["raw"]["figure_sources"] == {"answer_line": 4}
    assert ledger["calls_per_question"] == 1.25
    assert result["arms"]["raw"]["calls_per_question"] == 1.0
    found = result["retrieval"]
    assert found == {} if setting == "oracle" else found["page_mrr@3"]["mean"] == 1.0
    # Both arms read the same evidence, and the aggregate carries none of the text.
    assert "4,820" in provider.raw_evidence[CHANGE]
    written = (tmp_path / "report.json").read_text()
    progress = (tmp_path / "report.json.progress.jsonl").read_text()
    for text in ("Quillon", "Marrow", "Net sales", "4,820", "freight"):
        assert text not in written
    for text in ("Net sales", "4,820", "Freight revenue", "What "):
        assert text not in progress


async def test_an_outage_is_a_failure_not_a_wrong_answer_and_fails_the_run(
    tmp_path: Path, workload: service.Workload
) -> None:
    down = "What was Quillon Foods gross margin in 2023?"
    result = await service.run(arguments(tmp_path), workload, provider=Replay(failing=down))
    assert result["failed_questions"] == 1 and result["failure_rate"] == 0.25
    assert service.exit_code(result) == 1
    assert result["errors"] == {"ledger:ProviderError": 1, "raw:ProviderError": 1}
    for name in service.ARMS:
        assert result["arms"][name]["answered_or_abstained"] == 3
        assert result["arms"][name]["metrics"]["wrong_answer"]["mean"] == 0.0
    assert result["ledger_minus_raw"]["accuracy"]["n"] == 3


async def test_resume_reruns_only_unfinished_questions(
    tmp_path: Path, workload: service.Workload
) -> None:
    await service.run(arguments(tmp_path), workload, provider=Replay(ledger_failing=CHANGE))
    progress = tmp_path / "report.json.progress.jsonl"
    with progress.open("a") as handle:
        handle.write('{"id": "torn')  # Killed while writing.

    with pytest.raises(ValueError, match="--resume"):
        await service.run(arguments(tmp_path), workload, provider=Replay())
    provider = Replay()
    result = await service.run(arguments(tmp_path, "--resume"), workload, provider=provider)
    assert result["failed_questions"] == 0 and result["questions"] == 4
    assert list(provider.raw_evidence) == [CHANGE]
    again = Replay()
    await service.run(arguments(tmp_path, "--resume"), workload, provider=again)
    assert again.calls == 0
    with pytest.raises(ValueError, match="different run"):
        await service.run(
            arguments(tmp_path, "--resume", "--top-k", "3"), workload, provider=Replay()
        )


def embedding_stub(dimensions: int) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [1.0] * dimensions} for i in range(len(texts))]
        return httpx.Response(200, json={"model": "stub", "data": data})

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


EMBEDDING = (
    "--embedding-url",
    "http://127.0.0.1:9/v1",
    "--embedding-model",
    "stub",
    "--embedding-dimensions",
    "32",
)


async def test_datasets_are_indexed_into_an_in_process_collection(
    tmp_path: Path, workload: service.Workload
) -> None:
    args = arguments(tmp_path, *EMBEDDING)
    store = await service.make_store(service.build_settings(args), args.qdrant_url)
    assert isinstance(store, QdrantRetriever)
    await store._embedding_client.aclose()
    store._embedding_client = embedding_stub(32)
    result = await service.run(args, workload, provider=Replay(), store=store)
    assert result["failed_questions"] == 0
    assert result["identity"]["index"]["backend"] == "qdrant"
    assert result["retrieval"]["page_hit"]["mean"] == 1.0


async def test_own_golden_file_is_measured_against_an_ingested_collection(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    question = "What were Quillon Foods net sales in 2023, in millions?"
    golden.write_text(
        json.dumps(
            {"question": question, "value": 4.82, "unit": "USD billion", "document_ids": ["q-10k"]}
        )
        + "\n"
    )
    output = tmp_path / "own.json"
    args = service.parse_args(
        ["--golden", str(golden), "--tenant", "acme", "--groups", "finance"]
        + ["--qdrant-url", ":memory:", "--collection", "acme_docs", "--output", str(output)]
        + list(EMBEDDING)
    )
    store = await service.make_store(service.build_settings(args), args.qdrant_url)
    assert isinstance(store, QdrantRetriever)
    await store._embedding_client.aclose()
    store._embedding_client = embedding_stub(32)
    document = Document(
        id="q-10k",
        tenant_id="acme",
        title="Quillon Foods 2023 annual report",
        text=TABLES["quillon"],
        source="urn:test:quillon",
        published_at=date(2024, 2, 1),
        allowed_groups=["finance"],
    )
    await store.upsert(chunk_document(document))

    result = await service.run(args, service.load_workload(args), provider=Replay(), store=store)
    assert result["failed_questions"] == 0
    for name in service.ARMS:
        assert result["arms"][name]["metrics"]["accuracy"]["mean"] == 1.0
    assert result["retrieval"]["page_hit"]["mean"] == 1.0
    assert result["identity"]["dataset"]["name"] == "golden"


def test_financebench_filings_are_shared_and_long_prose_answers_are_not_scored(
    tmp_path: Path,
) -> None:
    def row(number: int, question: str, answer: str) -> dict[str, Any]:
        return {
            "financebench_id": f"id_{number}",
            "company": "Marrow Freight",
            "doc_name": "MARROW_2023_10K",
            "doc_type": "10k",
            "doc_period": 2023,
            "doc_link": "urn:test:marrow",
            "question": question,
            "answer": answer,
            "question_type": "metrics-generated",
            "evidence": [
                {
                    "doc_name": "MARROW_2023_10K",
                    "evidence_page_num": 3,
                    "evidence_text": "Freight revenue 77,400",
                    "evidence_text_full_page": TABLES["marrow"],
                }
            ],
        }

    path = tmp_path / "financebench.jsonl"
    prose = "Management attributes the change to a mix of pricing, volume and new routes."
    path.write_text(
        json.dumps(row(1, "Freight revenue in USD thousands?", "$77400.00"))
        + "\n"
        + json.dumps(row(2, "Why did it change?", prose))
        + "\n"
    )
    workload = service.financebench_workload(path, "0" * 64)
    assert [d.allowed_groups for d in workload.documents] == [[]]
    number, text = (case.gold for case in workload.cases)
    assert (number.value, number.scale) == (77400, "thousand")
    assert not text.scorable


def test_golden_lines_and_test_splits_are_checked(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"question": "Q?"}\n')
    with pytest.raises(ValueError, match="line 1"):
        service.golden_workload(bad)
    for argv in (
        ["--dataset", "t2-ragbench-finqa", "--split", "test"],
        ["--dataset", "t2-ragbench-convfinqa", "--split", "dev"],
        ["--golden", "g.jsonl"],
    ):
        with pytest.raises(SystemExit):
            service.parse_args([*argv, "--output", str(tmp_path / "r.json")])


async def test_tokens_and_calls_are_read_from_the_provider_responses(
    tmp_path: Path, workload: service.Workload
) -> None:
    args = arguments(tmp_path, "--llm-base-url", "http://127.0.0.1:9/v1", "--llm-model", "stub-llm")
    provider = make_provider(service.build_settings(args))
    assert isinstance(provider, OpenAIProvider)

    def handle(request: httpx.Request) -> httpx.Response:
        message = {"role": "assistant", "content": "NO_ANSWER"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2},
            },
        )

    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    result = await service.run(args, workload, provider=provider)
    for name in service.ARMS:
        arm = result["arms"][name]
        assert arm["metrics"]["abstention"]["mean"] == 1.0
        assert arm["metrics"]["wrong_answer"]["mean"] == 0.0
        calls = arm["calls_per_question"] * 4
        assert arm["tokens"] == {"prompt_tokens": 11 * calls, "completion_tokens": 2 * calls}
    assert result["identity"]["model"] == "stub-llm"


def test_public_datasets_never_write_to_the_environment_qdrant(tmp_path: Path) -> None:
    args = arguments(tmp_path)
    assert args.qdrant_url == service.IN_PROCESS and args.split == "dev"


def test_the_pages_of_every_split_are_searched_but_only_one_splits_questions_are_asked(
    tmp_path: Path,
) -> None:
    asked, others = tmp_path / "dev.jsonl", tmp_path / "train.jsonl"
    asked.write_text("".join(json.dumps(row) + "\n" for row in rows()[:1]))
    others.write_text("".join(json.dumps(row) + "\n" for row in rows()))
    loaded = service.t2_workload(asked, "t2-ragbench-finqa", "dev", "0", [others, asked])
    assert [case.id for case in loaded.cases] == ["q0"]
    assert {page.id for page in loaded.documents} == {"quillon", "marrow"}


@pytest.mark.parametrize(
    ("rank", "hit", "recall", "mrr"), [(0, 0, 0, 0), (1, 1, 1, 1), (3, 1, 1, 1 / 3), (4, 1, 0, 0)]
)
def test_page_metrics_follow_the_first_gold_page(
    rank: int, hit: float, recall: float, mrr: float
) -> None:
    metrics = service._page_metrics(rank)
    assert metrics == {"page_hit": hit, "page_recall@3": recall, "page_mrr@3": mrr}


async def test_the_calculated_answer_route_is_measured_and_can_be_switched_off(
    tmp_path: Path, workload: service.Workload
) -> None:
    model = ("--llm-base-url", "http://127.0.0.1:9/v1", "--llm-model", "replay")
    before = service.solver_outcomes("chat").get("answered", 0)
    result = await service.run(arguments(tmp_path, *model), workload, provider=Replay())
    ledger = result["arms"]["ledger"]
    assert ledger["metrics"]["accuracy"]["mean"] == 1.0
    assert result["solver_outcomes"]["answered"] > before
    assert ledger["figure_sources"] == {"calculation": 1, "text": 3}

    off = arguments(tmp_path / "off", *model, "--solver-samples", "0")
    assert service.build_settings(off).solver_enabled is False
    seen = service.solver_outcomes("chat")
    await service.run(off, workload, provider=Replay())
    assert service.solver_outcomes("chat") == seen
