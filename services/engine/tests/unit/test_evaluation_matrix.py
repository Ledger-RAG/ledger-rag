import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ledger_rag.evaluation import matrix, matrix_cli
from ledger_rag.evaluation.datasets.schema import (
    CorpusDocument,
    QAItem,
    Turn,
    Unit,
    write_jsonl,
)
from ledger_rag.evaluation.llm import Completion, GenerationConfig, _usage
from ledger_rag.evaluation.matrix import (
    AnthropicClient,
    Arm,
    Checkpoint,
    MatrixConfig,
    Pricing,
    RetrievalProfile,
    Task,
)
from ledger_rag.evaluation.scoring import parse_structured

COMPANIES = ("ACME", "BETA", "GAMMA", "DELTA")


def _document(company: str, revenue: int) -> CorpusDocument:
    identifier = f"bench/{company.lower()}"
    text = f"{company} revenue was {revenue} million in fiscal 2019."
    return CorpusDocument(
        id=identifier,
        tenant_id="bench",
        title=f"{company} annual report 2019",
        text=text,
        source="https://example.test",
        published_at=date(2020, 3, 1),
        allowed_groups=[f"company:{company}"],
        dataset="tatqa",
        company=company,
        fiscal_year=2019,
        units=[
            Unit(unit_id=f"{identifier}#paragraph_1", kind="text", text=text),
            Unit(
                unit_id=f"{identifier}#table",
                kind="table",
                text=f"| Revenue | {revenue} |",
                rows=[["Revenue", str(revenue)]],
            ),
        ],
    )


def _item(index: int, company: str, split: str, revenue: int, **extra: Any) -> QAItem:
    fields: dict[str, Any] = {
        "id": f"tatqa/{split}/{index}",
        "dataset": "tatqa",
        "split": split,
        "question": f"What was {company} revenue in fiscal 2019?",
        "answer": str(revenue),
        "answer_type": "number",
        "gold_document_ids": [f"bench/{company.lower()}"],
        "gold_unit_ids": [f"bench/{company.lower()}#paragraph_1"],
        "license": "CC-BY-4.0",
        "usage": "train_ok",
    }
    fields.update(extra)
    return QAItem(**fields)


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "tatqa" / "normalized"
    revenues = {company: 100 + 10 * index for index, company in enumerate(COMPANIES)}
    documents = [_document(company, revenue) for company, revenue in revenues.items()]
    items = [
        _item(index, company, split, revenues[company])
        for split in ("dev", "test")
        for index, company in enumerate(COMPANIES)
    ]
    items.append(
        _item(
            9,
            "ACME",
            "dev",
            0,
            question="By what percent did ACME margin change?",
            answer="12.5",
            answer_type="percent",
            scale="percent",
            turns=[Turn(role="user", content="Hi"), Turn(role="assistant", content="Hello")],
        )
    )
    write_jsonl(directory / "documents.jsonl", documents)
    write_jsonl(directory / "questions.jsonl", items)
    return directory


def dataset(directory: Path, split: str = "dev") -> matrix.DatasetSplit:
    return matrix.load_dataset("tatqa", split, dataset_dir=directory)


def gold_arm(label: str = "gold", **extra: Any) -> Arm:
    return Arm(label=label, provider="replay-gold", model="gold", **extra)


class FakeReader:
    """Answers from the context: the first number in C1, or a configured failure."""

    def __init__(
        self,
        *,
        fail: set[str] | None = None,
        error: str = "http_500",
        usage: dict[str, int] | None = None,
    ) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.fail = fail or set()
        self.error = error
        self.usage = usage or {"prompt_tokens": 100, "completion_tokens": 10}
        self.closed = False

    async def complete(
        self, config: GenerationConfig, messages: list[dict[str, str]]
    ) -> Completion:
        del config
        self.calls.append(messages)
        question = messages[-1]["content"]
        if any(company in question for company in self.fail):
            return Completion("", None, {}, 3, 50.0, error=self.error)
        import re

        numbers = re.findall(r"revenue was (\d+)", question)
        answer = numbers[0] if numbers else "INSUFFICIENT"
        if "BETA" in question.split("Question:")[-1] and numbers:
            answer = str(int(numbers[0]) + 1)  # deliberately wrong
        text = f"Working.\nANSWER: {answer}\nCONFIDENCE: 80\nCITATIONS: C1"
        return Completion(text, "stop", dict(self.usage), 1, 20.0)

    async def close(self) -> None:
        self.closed = True


def run(
    config: MatrixConfig,
    data: matrix.DatasetSplit,
    run_dir: Path,
    readers: dict[str, FakeReader] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    readers = readers or {}

    def factory(arm: Arm) -> FakeReader:
        return readers.setdefault(arm.label, FakeReader())

    return asyncio.run(matrix.run_matrix(config, data, run_dir, reader_factory=factory, **kwargs))


# --- Configuration ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("closed-book", RetrievalProfile("closed-book")),
        ("oracle", RetrievalProfile("oracle")),
        ("oracle+3", RetrievalProfile("oracle", 3)),
        ("retrieved@5", RetrievalProfile("retrieved", 5)),
    ],
)
def test_retrieval_profiles_parse(value: str, expected: RetrievalProfile) -> None:
    assert RetrievalProfile.parse(value) == expected


@pytest.mark.parametrize("value", ["retrieved@0", "retrieved@11", "oracle+0", "bm25", ""])
def test_invalid_retrieval_profiles(value: str) -> None:
    with pytest.raises(ValueError):
        RetrievalProfile.parse(value)


def test_arm_validation_rules() -> None:
    with pytest.raises(ValidationError, match="no seed"):
        Arm(label="a", provider="anthropic", model="m", seed=1)
    with pytest.raises(ValidationError, match="output_config"):
        Arm(label="a", provider="anthropic", model="m", extra_body={"output_config": {}})
    with pytest.raises(ValidationError, match="extra_body may not set"):
        Arm(label="a", provider="openai", model="m", extra_body={"messages": []})
    with pytest.raises(ValidationError, match="label"):
        Arm(label="bad label", provider="openai", model="m")
    with pytest.raises(ValidationError, match="concurrency 8"):
        Arm(label="a", provider="openai", model="m", concurrency=16)
    with pytest.raises(ValidationError, match="UPPER_SNAKE"):
        Arm(label="a", provider="openai", model="m", key_env="sk-secret")
    with pytest.raises(ValidationError, match="Unknown retrieval"):
        Arm(label="a", provider="openai", model="m", retrieval_profile="bm25")
    arm = Arm(label="a", provider="anthropic", model="m")
    assert (arm.base_url_env, arm.key_env) == (
        "LEDGER_ANTHROPIC_BASE_URL",
        "LEDGER_ANTHROPIC_API_KEY",
    )


def test_fingerprint_ignores_label_and_pricing_but_not_generation() -> None:
    base = Arm(label="a", provider="openai", model="m", temperature=0.0)
    price = Pricing(input_per_mtok=1, output_per_mtok=2, source="test")
    same = Arm(label="b", provider="openai", model="m", temperature=0.0, pricing=price)
    assert base.fingerprint() == same.fingerprint()
    for changed in (
        Arm(label="a", provider="openai", model="m2", temperature=0.0),
        Arm(label="a", provider="openai", model="m", temperature=0.5),
        Arm(label="a", provider="openai", model="m", retrieval_profile="retrieved@3"),
        Arm(label="a", provider="openai", model="m", reasoning_effort="high"),
    ):
        assert changed.fingerprint() != base.fingerprint()


def test_config_rejects_duplicate_and_identical_arms() -> None:
    with pytest.raises(ValidationError, match="Duplicate arm labels"):
        MatrixConfig(arms=[gold_arm("x"), gold_arm("x", retrieval_profile="closed-book")])
    with pytest.raises(ValidationError, match="identical"):
        MatrixConfig(arms=[gold_arm("x"), gold_arm("y")])
    with pytest.raises(ValidationError, match="baseline"):
        MatrixConfig(
            arms=[
                gold_arm("x", baseline=True),
                gold_arm("y", retrieval_profile="closed-book", baseline=True),
            ]
        )


def test_load_config_expands_registry_arms(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "hosted-x.toml").write_text(
        'id = "hosted-x"\n[serving]\nkind = "hosted"\nmodel = "x-1"\n'
        'base_url_env = "X_URL"\nkey_env = "X_KEY"\nrequests_per_minute = 30\n'
        '[modes.off]\nreasoning_effort = "none"\n[modes.high]\nreasoning_effort = "high"\n'
        "max_tokens = 8192\n"
    )
    path = tmp_path / "arms.json"
    path.write_text(
        json.dumps(
            {
                "seed": 3,
                "arms": [
                    {"label": "x-off", "registry": "hosted-x"},
                    {"label": "x-high", "registry": "hosted-x", "mode": "high", "baseline": True},
                ],
            }
        )
    )
    config = matrix.load_config(path, models_dir, limit=5)
    off, high = config.arms
    assert (off.provider, off.model, off.reasoning_mode, off.reasoning_effort) == (
        "openai",
        "x-1",
        "off",
        "none",
    )
    assert (high.max_tokens, high.base_url_env, high.key_env) == (8192, "X_URL", "X_KEY")
    assert high.requests_per_minute == 30
    assert config.seed == 3 and config.limit == 5 and config.baseline.label == "x-high"
    path.write_text(json.dumps([{"label": "y", "provider": "openai", "model": "m", "mode": "x"}]))
    with pytest.raises(ValueError, match="registry"):
        matrix.load_config(path, models_dir)


def test_pricing_separates_cached_and_written_prompt_tokens() -> None:
    pricing = Pricing(
        input_per_mtok=4,
        output_per_mtok=20,
        cached_input_per_mtok=0.4,
        cache_write_per_mtok=5,
        source="test",
    )
    usage = {
        "prompt_tokens": 1_000_000,
        "cached_prompt_tokens": 500_000,
        "cache_write_tokens": 100_000,
        "completion_tokens": 100_000,
    }
    assert pricing.cost(usage) == pytest.approx(0.4 * 4 + 0.5 * 0.4 + 0.1 * 5 + 0.1 * 20)
    plain = Pricing(input_per_mtok=1, output_per_mtok=1, source="t")
    assert plain.cost({"prompt_tokens": 10, "cached_prompt_tokens": 4}) == pytest.approx(1e-5)


def test_openai_usage_records_cached_prompt_tokens() -> None:
    payload = {
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 6},
        }
    }
    assert _usage(payload)["cached_prompt_tokens"] == 6
    assert "cached_prompt_tokens" not in _usage({"usage": {"prompt_tokens": 1}})


# --- Datasets and splits ------------------------------------------------------------


def test_dataset_version_hashes_inputs_and_filters_split(dataset_dir: Path) -> None:
    dev = dataset(dataset_dir)
    assert {item.split for item in dev.items} == {"dev"} and len(dev.items) == 5
    assert dev.version == dataset(dataset_dir).version
    assert dev.version != dataset(dataset_dir, "test").version
    assert not dev.held_out and dataset(dataset_dir, "test").held_out
    with pytest.raises(ValueError, match="available"):
        dataset(dataset_dir, "train")
    with pytest.raises(ValueError, match="not normalized"):
        matrix.load_dataset("tatqa", "dev", dataset_dir=dataset_dir / "missing")
    with pytest.raises(ValueError, match="Unknown dataset"):
        matrix.load_dataset("nope", "dev")


def test_finqa_raw_dataset_loads(tmp_path: Path) -> None:
    example = {
        "id": "ACME/2019/page_7.pdf-1",
        "filename": "ACME/2019/page_7.pdf",
        "pre_text": ["revenue grew ."],
        "post_text": [],
        "table": [["", "2019"], ["revenue", "120"]],
        "qa": {"question": "what was revenue?", "answer": "120", "exe_ans": 120.0},
    }
    (tmp_path / "dev.json").write_text(json.dumps([example]))
    data = matrix.load_dataset("finqa", "dev", dataset_dir=tmp_path)
    assert data.items[0].answer == "120" and data.items[0].metadata["cluster"] == "ACME/2019"
    assert list(data.files) == ["dev.json"]


def test_held_out_split_is_refused_without_allow_test(dataset_dir: Path, tmp_path: Path) -> None:
    test_split = dataset(dataset_dir, "test")
    with pytest.raises(matrix.HeldOutSplitError, match="held-out"):
        run(MatrixConfig(arms=[gold_arm()]), test_split, tmp_path / "run")
    artifact = run(MatrixConfig(arms=[gold_arm()], allow_test=True), test_split, tmp_path / "r2")
    assert artifact["held_out"] is True
    assert artifact["warnings"][0] == matrix.HELD_OUT_WARNING
    assert "WARNING" in matrix.render_markdown(artifact)


# --- Running and scoring ------------------------------------------------------------


def test_replay_gold_fixture_scores_perfectly_and_is_labelled(
    dataset_dir: Path, tmp_path: Path
) -> None:
    config = MatrixConfig(arms=[gold_arm()], abstention_probes=3, bootstrap_samples=200)
    artifact = run(config, dataset(dataset_dir), tmp_path / "run")
    summary = artifact["arms"]["gold"]
    assert artifact["evidence"] == "fixture" and summary["evidence"] == "fixture"
    assert summary["tasks"] == 8 and summary["answerable"] == 5
    assert summary["metrics"]["exact"]["mean"] == 1.0
    assert summary["metrics"]["citation_grounding"]["mean"] == 1.0
    assert summary["abstention"]["precision"] == 1.0 and summary["abstention"]["recall"] == 1.0
    assert summary["failures"]["count"] == 0
    assert artifact["execution"]["new_calls"] == {"gold": 8}


def test_abstention_probes_use_other_company_documents(dataset_dir: Path) -> None:
    data = dataset(dataset_dir)
    probes = matrix.abstention_probes(data.items, data.documents, 3, seed=1)
    assert len(probes) == 3
    for probe in probes:
        assert probe.should_abstain and probe.context_document_ids is not None
        assert not set(probe.context_document_ids) & set(probe.item.gold_document_ids)
    assert probes == matrix.abstention_probes(data.items, data.documents, 3, seed=1)


def test_failures_preserve_denominator_and_count_as_wrong(
    dataset_dir: Path, tmp_path: Path
) -> None:
    readers = {"model": FakeReader(fail={"GAMMA"}, error="deadline")}
    arm = Arm(label="model", provider="vllm", model="m", temperature=0.0)
    artifact = run(
        MatrixConfig(arms=[arm], bootstrap_samples=200),
        dataset(dataset_dir),
        tmp_path / "run",
        readers,
    )
    summary = artifact["arms"]["model"]
    rows = artifact["rows"]["model"]
    assert summary["tasks"] == 5 and len(rows) == 5
    # ACME and DELTA right, BETA wrong, GAMMA timed out, percent item wrong (no %).
    assert summary["metrics"]["exact"]["mean"] == pytest.approx(2 / 5)
    assert summary["metrics"]["exact"]["n"] == 5
    assert summary["failures"] == summary["failures"] | {"count": 1, "timeouts": 1}
    assert summary["metrics"]["timeout_rate"]["mean"] == pytest.approx(1 / 5)
    failed = next(row for row in rows if row["failed"])
    assert failed["exact"] is False and failed["grounded"] is False
    assert failed["abstained"] is False
    assert readers["model"].closed
    assert artifact["evidence"] == "measured"
    # Multi-turn history is passed through as chat turns.
    percent_call = next(c for c in readers["model"].calls if "margin" in c[-1]["content"])
    assert [m["role"] for m in percent_call] == ["system", "user", "assistant", "user"]


def test_resume_reuses_responses_and_retry_failed_only_recalls_failures(
    dataset_dir: Path, tmp_path: Path
) -> None:
    data = dataset(dataset_dir)
    arm = Arm(label="model", provider="vllm", model="m")
    run_dir = tmp_path / "run"
    first = {"model": FakeReader(fail={"GAMMA"})}
    run(MatrixConfig(arms=[arm]), data, run_dir, first)
    assert len(first["model"].calls) == 5

    second = {"model": FakeReader()}
    artifact = run(MatrixConfig(arms=[arm]), data, run_dir, second)
    assert second["model"].calls == []  # nothing re-spent, failures re-used as failures
    assert artifact["execution"]["reused_responses"] == {"model": 5}
    assert artifact["arms"]["model"]["failures"]["count"] == 1

    third = {"model": FakeReader()}
    artifact = run(MatrixConfig(arms=[arm], retry_failed=True), data, run_dir, third)
    assert len(third["model"].calls) == 1
    assert artifact["arms"]["model"]["failures"]["count"] == 0
    assert artifact["arms"]["model"]["failures"]["first_attempt_failures"] == 1
    retried = next(row for row in artifact["rows"]["model"] if row["prior_errors"])
    assert retried["prior_errors"] == ["http_500"]


def test_new_arm_in_same_run_dir_only_calls_new_arm(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    a = Arm(label="a", provider="vllm", model="m")
    b = Arm(label="b", provider="vllm", model="m2")
    run(MatrixConfig(arms=[a]), data, tmp_path / "run")
    readers = {"a": FakeReader(), "b": FakeReader()}
    run(MatrixConfig(arms=[a, b]), data, tmp_path / "run", readers)
    assert readers["a"].calls == [] and len(readers["b"].calls) == 5


def test_checkpoint_tolerates_torn_last_line_and_rejects_prompt_drift(
    dataset_dir: Path, tmp_path: Path
) -> None:
    data = dataset(dataset_dir)
    arm = gold_arm()
    run_dir = tmp_path / "run"
    run(MatrixConfig(arms=[arm]), data, run_dir)
    path = run_dir / "responses.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])
    artifact = run(MatrixConfig(arms=[arm]), data, run_dir)
    assert artifact["execution"]["new_calls"] == {"gold": 1}

    tampered = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(tampered) == len(lines)
    tampered[0]["messages_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(record) + "\n" for record in tampered))
    with pytest.raises(ValueError, match="prompt mismatch"):
        run(MatrixConfig(arms=[arm]), data, run_dir)

    path.write_text('{bad\n{"key": "k"}\n')
    with pytest.raises(ValueError, match="Corrupt checkpoint line 1"):
        Checkpoint(path)


def test_max_new_calls_cap_and_plan_callback(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    arm = Arm(label="model", provider="vllm", model="m")
    with pytest.raises(ValueError, match="cap of 3"):
        run(MatrixConfig(arms=[arm]), data, tmp_path / "run", max_new_calls=3)
    assert not (tmp_path / "run" / "responses.jsonl").exists()
    seen: list[dict[str, int]] = []
    run(
        MatrixConfig(arms=[arm, gold_arm()]),
        data,
        tmp_path / "run",
        on_plan=seen.append,
    )
    assert seen == [{"model": 5, "gold": 0}]


def test_limit_sampling_is_seeded(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    first = matrix.plan_tasks(data, MatrixConfig(arms=[gold_arm()], limit=3, seed=5))
    again = matrix.plan_tasks(data, MatrixConfig(arms=[gold_arm()], limit=3, seed=5))
    assert [t.id for t in first] == [t.id for t in again] and len(first) == 3


def test_retrieval_profiles_build_expected_contexts(dataset_dir: Path) -> None:
    data = dataset(dataset_dir)
    task = Task(id=data.items[0].id, item=data.items[0], cluster="c")
    builder = matrix.ContextBuilder(data, None, seed=1)

    async def contexts() -> dict[str, list[str]]:
        out = {}
        for name in ("closed-book", "oracle", "oracle+2", "retrieved@2"):
            blocks, _ = await builder.build(task, RetrievalProfile.parse(name))
            out[name] = [block.document_id for block in blocks]
        return out

    built = asyncio.run(contexts())
    assert built["closed-book"] == []
    assert built["oracle"] == ["bench/acme"]
    assert len(built["oracle+2"]) == 3 and "bench/acme" in built["oracle+2"]
    assert built["retrieved@2"][0] == "bench/acme"
    assert matrix.build_messages(task.item, [])[-1]["content"].startswith(
        "Context:\n(no context provided)"
    )


def test_retrieval_respects_explicit_principal_groups(dataset_dir: Path) -> None:
    data = dataset(dataset_dir)
    task = Task(id=data.items[0].id, item=data.items[0], cluster="c")
    builder = matrix.ContextBuilder(data, ["company:BETA"], seed=1)
    blocks, _ = asyncio.run(builder.build(task, RetrievalProfile("retrieved", 3)))
    assert {block.document_id for block in blocks} <= {"bench/beta"}


@pytest.mark.parametrize(
    ("answer", "item_fields", "expected"),
    [
        ("ANSWER: 12.5%", {"answer": "12.5", "answer_type": "percent", "scale": "percent"}, True),
        ("ANSWER: 12.5", {"answer": "12.5", "answer_type": "percent", "scale": "percent"}, False),
        ("ANSWER: 1,234", {"answer": "1234", "answer_type": "number"}, True),
        ("ANSWER: 1235", {"answer": "1234", "answer_type": "number"}, False),
        ("ANSWER: 1234.0", {"answer": "1234", "answer_type": "number"}, True),
        (
            "ANSWER: 0.2",
            {"answer": "0.2", "answer_type": "number", "metadata": {"answer_text": "20%"}},
            True,
        ),
        ("ANSWER: yes", {"answer": "yes", "answer_type": "yes_no"}, True),
        (
            "ANSWER: b | a",
            {"answer": "a | b", "answers": ["a", "b"], "answer_type": "multi_span"},
            True,
        ),
        ("ANSWER: INSUFFICIENT", {"answer": "5", "answer_type": "number"}, False),
    ],
)
def test_answer_scoring(answer: str, item_fields: dict[str, Any], expected: bool) -> None:
    item = _item(1, "ACME", "dev", 0, **item_fields)
    exact, _ = matrix.score_answer(parse_structured(answer), item, 0.01)
    assert exact is expected


def test_grounding_requires_valid_gold_citations(dataset_dir: Path) -> None:
    item = dataset(dataset_dir).items[0]
    task = Task(id=item.id, item=item, cluster="c")
    base = {"context_document_ids": ["bench/acme", "bench/beta"], "finish_reason": "stop"}
    good = matrix.score_record(task, base | {"response_tail": "ANSWER: 100\nCITATIONS: C1"}, 0.01)
    wrong = matrix.score_record(task, base | {"response_tail": "ANSWER: 100\nCITATIONS: C2"}, 0.01)
    invalid = matrix.score_record(
        task, base | {"response_tail": "ANSWER: 100\nCITATIONS: C1, C9"}, 0.01
    )
    none = matrix.score_record(task, base | {"response_tail": "ANSWER: 100"}, 0.01)
    assert good["grounded"] and good["exact"]
    assert not wrong["grounded"] and not invalid["grounded"] and not none["grounded"]
    assert invalid["invalid_citations"] == 1


def test_never_run_tasks_score_as_failures(dataset_dir: Path) -> None:
    data = dataset(dataset_dir)
    config = MatrixConfig(arms=[gold_arm()], bootstrap_samples=200)
    tasks = matrix.plan_tasks(data, config)
    artifact = matrix.build_artifact(config, data, tasks, {}, [])
    summary = artifact["arms"]["gold"]
    assert summary["failures"]["by_error"] == {"not_run": 5}
    assert summary["metrics"]["exact"]["mean"] == 0.0


def test_paired_deltas_pareto_cost_and_markdown(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    cheap = Pricing(input_per_mtok=1, output_per_mtok=1, source="list price page")
    dear = Pricing(input_per_mtok=100, output_per_mtok=100, source="list price page")
    arms = [
        gold_arm("gold", baseline=True),
        Arm(label="cheap", provider="vllm", model="m", pricing=cheap),
        Arm(label="dear", provider="vllm", model="m2", pricing=dear),
    ]
    artifact = run(MatrixConfig(arms=arms, bootstrap_samples=500), data, tmp_path / "run")
    assert artifact["evidence"] == "mixed"
    cost = artifact["arms"]["cheap"]["cost"]
    # 5 queries x (100 prompt + 10 completion) tokens at $1/MTok.
    assert cost["estimated_usd_per_1k_queries"] == pytest.approx(0.11)
    assert artifact["arms"]["gold"]["cost"] == {"priced": False}
    delta = artifact["paired_vs_baseline"]["cheap"]["exact"]
    # cheap: ACME, GAMMA, DELTA right; BETA wrong; percent item wrong (no % sign).
    assert delta["delta"] == pytest.approx(-0.4)
    assert delta["significant"] in {True, False}
    # Fixture arms never sit on the front beside measured arms; dear is dominated by cheap.
    assert artifact["pareto_front"] == ["cheap"]
    json_path, markdown_path = matrix.write_outputs(artifact, tmp_path / "run")
    markdown = markdown_path.read_text()
    assert "| `cheap` | measured | vllm / m |" in markdown
    assert "Paired deltas vs `gold`" in markdown
    reloaded = json.loads(json_path.read_text())
    assert reloaded["manifest"]["prompt"]["version"] == matrix.PROMPT_VERSION
    serialized = json_path.read_text()
    assert matrix.SYSTEM_PROMPT[:40] not in serialized
    assert "revenue was 100 million" not in serialized


def test_artifact_is_reproducible_from_checkpoint(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    config = MatrixConfig(arms=[Arm(label="m", provider="vllm", model="m")], abstention_probes=2)
    first = run(config, data, tmp_path / "run")
    second = run(config, data, tmp_path / "run")
    for key in ("arms", "paired_vs_baseline", "pareto_front", "rows"):
        assert first[key] == second[key]


def test_pareto_front_marks_dominated_arms() -> None:
    def summary(exact: float, p50: float, cost: float | None) -> dict[str, Any]:
        return {
            "metrics": {"exact": {"mean": exact}},
            "latency": {"total": {"p50_ms": p50}},
            "cost": {"estimated_usd_per_1k_queries": cost},
        }

    front = matrix.pareto_front(
        {
            "fast": summary(0.6, 100, 1.0),
            "accurate": summary(0.9, 900, 5.0),
            "dominated": summary(0.5, 200, 2.0),
            "unpriced": summary(0.55, 50, None),
        }
    )
    assert front == ["fast", "accurate", "unpriced"]


# --- Anthropic client ------------------------------------------------------------------


def test_anthropic_body_maps_system_effort_and_merges_turns() -> None:
    config = GenerationConfig(
        model="claude-x", temperature=None, max_tokens=64, reasoning_effort="low"
    )
    body = AnthropicClient.body(
        config,
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ],
    )
    assert body == {
        "model": "claude-x",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "a\n\nb"}],
        "system": "S",
        "output_config": {"effort": "low"},
    }


def test_anthropic_client_retries_overload_and_parses_usage() -> None:
    sent: list[httpx.Request] = []
    responses = iter(
        [
            httpx.Response(529, headers={"retry-after": "0"}),
            httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "ANSWER: 1"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "cache_read_input_tokens": 30,
                        "cache_creation_input_tokens": 2,
                    },
                },
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return next(responses)

    async def call() -> Completion:
        client = AnthropicClient(
            "https://api.example.test/v1", "k", transport=httpx.MockTransport(handler)
        )
        try:
            return await client.complete(
                GenerationConfig(model="m", max_tokens=8), [{"role": "user", "content": "q"}]
            )
        finally:
            await client.close()

    completion = asyncio.run(call())
    assert completion.error is None and completion.text == "ANSWER: 1"
    assert completion.attempts == 2 and completion.reasoning_chars == 3
    assert completion.finish_reason == "stop"
    assert completion.usage == {
        "prompt_tokens": 42,
        "cached_prompt_tokens": 30,
        "cache_write_tokens": 2,
        "completion_tokens": 5,
        "total_tokens": 47,
    }
    assert sent[0].url.path == "/v1/messages"
    assert sent[0].headers["anthropic-version"] == "2023-06-01"


def test_anthropic_refusal_and_client_errors_are_failures() -> None:
    def refusal(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"content": [{"type": "text", "text": "no"}], "stop_reason": "refusal"}
        )

    def bad_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "secret prompt echoed"}})

    async def call(handler: Any) -> Completion:
        client = AnthropicClient("https://a.test/v1", "k", transport=httpx.MockTransport(handler))
        try:
            return await client.complete(
                GenerationConfig(model="m"), [{"role": "user", "content": "q"}]
            )
        finally:
            await client.close()

    refused = asyncio.run(call(refusal))
    assert refused.error == "refusal" and refused.text == ""
    failed = asyncio.run(call(bad_request))
    assert failed.error == "http_400" and failed.attempts == 1


def test_make_reader_requires_named_environment() -> None:
    arm = Arm(label="a", provider="openai", model="m")
    with pytest.raises(ValueError, match="LEDGER_LLM_BASE_URL"):
        matrix.make_reader(arm, {})
    with pytest.raises(ValueError, match="LEDGER_LLM_API_KEY"):
        matrix.make_reader(arm, {"LEDGER_LLM_BASE_URL": "https://x.test/v1"})
    anthropic = Arm(label="c", provider="anthropic", model="m")
    reader = matrix.make_reader(anthropic, {"LEDGER_ANTHROPIC_API_KEY": "k"})
    assert isinstance(reader, AnthropicClient)
    asyncio.run(reader.close())
    with pytest.raises(ValueError, match="no reader"):
        matrix.make_reader(gold_arm(), {})


# --- CLI ---------------------------------------------------------------------------------


def _arms_file(tmp_path: Path, arms: list[dict[str, Any]]) -> Path:
    path = tmp_path / "arms.json"
    path.write_text(json.dumps({"arms": arms, "bootstrap_samples": 200}))
    return path


def test_cli_run_score_and_dry_run(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arms = _arms_file(
        tmp_path,
        [
            {"label": "gold", "provider": "replay-gold", "model": "gold"},
            {
                "label": "closed",
                "provider": "replay-gold",
                "model": "gold",
                "retrieval_profile": "closed-book",
            },
        ],
    )
    common = [
        "--dataset",
        "tatqa",
        "--dataset-dir",
        str(dataset_dir),
        "--arms",
        str(arms),
        "--run-dir",
        str(tmp_path / "run"),
    ]
    assert matrix_cli.main(["run", *common, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["new_calls"] == {"gold": 0, "closed": 0}
    assert matrix_cli.main(["run", *common, "--abstention-probes", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert Path(out["leaderboard"]).read_text().startswith("# Benchmark matrix: tatqa/dev")
    assert matrix_cli.main(["score", *common, "--abstention-probes", "2"]) == 0
    artifact = json.loads((tmp_path / "run" / "matrix.json").read_text())
    assert artifact["manifest"]["sample"]["abstention_probes"] == 2


def test_cli_refuses_held_out_and_unconfirmed_paid_runs(
    dataset_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gold = _arms_file(tmp_path, [{"label": "gold", "provider": "replay-gold", "model": "g"}])
    common = [
        "--dataset",
        "tatqa",
        "--dataset-dir",
        str(dataset_dir),
        "--run-dir",
        str(tmp_path / "run"),
    ]
    assert matrix_cli.main(["run", *common, "--arms", str(gold), "--split", "test"]) == 2
    assert "held-out" in capsys.readouterr().err
    assert (
        matrix_cli.main(["run", *common, "--arms", str(gold), "--split", "test", "--allow-test"])
        == 0
    )
    assert "HELD-OUT SPLIT" in capsys.readouterr().err

    paid = tmp_path / "paid.json"
    paid.write_text(json.dumps([{"label": "p", "provider": "openai", "model": "m"}]))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setenv("LEDGER_LLM_BASE_URL", "https://x.test/v1")
    monkeypatch.setenv("LEDGER_LLM_API_KEY", "secret-value")
    code = matrix_cli.main(
        ["run", *common, "--arms", str(paid), "--run-dir", str(tmp_path / "paid")]
    )
    err = capsys.readouterr().err
    assert code == 2 and "--yes" in err and "secret-value" not in err


def test_cli_reports_config_errors_without_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dataset_dir: Path
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps([{"label": "x", "provider": "openai", "model": "m", "key_env": "sk-live-abc"}])
    )
    code = matrix_cli.main(
        [
            "run",
            "--dataset",
            "tatqa",
            "--dataset-dir",
            str(dataset_dir),
            "--arms",
            str(bad),
            "--run-dir",
            str(tmp_path / "r"),
        ]
    )
    err = capsys.readouterr().err
    assert code == 2 and "UPPER_SNAKE" in err and "sk-live-abc" not in err


def test_cli_audit_exit_code(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # dev and test share questions and evidence in the fixture: leakage must fail.
    output = tmp_path / "audit.json"
    code = matrix_cli.main(
        ["audit", "--dataset", "tatqa", "--dataset-dir", str(dataset_dir), "--output", str(output)]
    )
    report = json.loads(output.read_text())
    assert code == 1 and "cross_split_exact_question" in report["failures"]
    assert set(report["files_sha256"]) == {"documents.jsonl", "questions.jsonl"}
    capsys.readouterr()
    clean = tmp_path / "clean"
    documents = [_document("ACME", 100)]
    write_jsonl(clean / "documents.jsonl", documents)
    write_jsonl(clean / "questions.jsonl", [_item(1, "ACME", "dev", 100)])
    assert matrix_cli.main(["audit", "--dataset", "tatqa", "--dataset-dir", str(clean)]) == 0


# --- Regression tests from review -------------------------------------------------------


def test_held_out_guard_is_case_insensitive_and_finqa_splits_are_fixed(tmp_path: Path) -> None:
    held = matrix.DatasetSplit("x", "Test", "v", {}, [], {})
    with pytest.raises(matrix.HeldOutSplitError):
        matrix.check_split(held, allow_test=False)
    with pytest.raises(ValueError, match="FinQA splits"):
        matrix.load_dataset("finqa", "Test", dataset_dir=tmp_path)


def test_arms_file_cannot_unseal_test_or_retry(tmp_path: Path) -> None:
    for flag in ("allow_test", "retry_failed"):
        path = tmp_path / f"{flag}.json"
        path.write_text(
            json.dumps(
                {flag: True, "arms": [{"label": "g", "provider": "replay-gold", "model": "g"}]}
            )
        )
        with pytest.raises(ValueError, match="command line"):
            matrix.load_config(path)


def test_prompt_drift_is_detected_before_any_call(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    arm = Arm(label="m", provider="vllm", model="m", retrieval_profile="oracle+2")
    run(MatrixConfig(arms=[arm], seed=1), data, tmp_path / "run")
    readers = {"m": FakeReader()}
    plans: list[dict[str, int]] = []
    with pytest.raises(ValueError, match="prompt mismatch"):
        run(MatrixConfig(arms=[arm], seed=2), data, tmp_path / "run", readers, on_plan=plans.append)
    assert plans == [] and readers["m"].calls == []


def test_endpoint_change_refuses_cached_responses(dataset_dir: Path, tmp_path: Path) -> None:
    data = dataset(dataset_dir)
    arm = Arm(label="m", provider="vllm", model="m")
    first = {"LEDGER_LLM_SERVE_URL": "https://a.modal.run/v1"}
    run(MatrixConfig(arms=[arm]), data, tmp_path / "run", environ=first)
    record = json.loads((tmp_path / "run" / "responses.jsonl").read_text().splitlines()[0])
    assert record["endpoint_sha256"] and "a.modal.run" not in json.dumps(record)
    run(MatrixConfig(arms=[arm]), data, tmp_path / "run", environ=first)  # same: reused
    with pytest.raises(ValueError, match="endpoint mismatch"):
        run(
            MatrixConfig(arms=[arm]),
            data,
            tmp_path / "run",
            environ={"LEDGER_LLM_SERVE_URL": "https://b.modal.run/v1"},
        )


def test_dataset_version_ignores_other_splits(dataset_dir: Path) -> None:
    before = dataset(dataset_dir).version
    path = dataset_dir / "questions.jsonl"
    path.write_text(path.read_text() + _item(77, "ACME", "train", 100).model_dump_json() + "\n")
    assert dataset(dataset_dir).version == before


def test_load_dataset_rejects_duplicate_ids_and_missing_gold(dataset_dir: Path) -> None:
    path = dataset_dir / "questions.jsonl"
    original = path.read_text()
    path.write_text(original + _item(0, "ACME", "dev", 100).model_dump_json() + "\n")
    with pytest.raises(ValueError, match="unique"):
        dataset(dataset_dir)
    missing = _item(50, "ACME", "dev", 1, gold_document_ids=["nowhere"], gold_unit_ids=[])
    path.write_text(original + missing.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="absent"):
        dataset(dataset_dir)


def test_clusters_follow_the_source_filing() -> None:
    fb = _item(1, "ACME", "open_source", 1, metadata={"doc_name": "ACME_2019_10K"})
    assert matrix.cluster_of(fb) == "ACME_2019_10K"
    turn = _item(2, "ACME", "dev", 1, metadata={"conversation_id": "c1"})
    assert matrix.cluster_of(turn) == "bench/acme"
    assert matrix.cluster_of(_item(3, "ACME", "dev", 1, metadata={"cluster": "r"})) == "r"


def test_finqa_percent_scale_gold_is_scored_on_ratio_scale() -> None:
    item = _item(
        1, "ACME", "dev", 0, answer="14.1", answer_type="number", metadata={"answer_text": "14.1%"}
    )
    assert matrix.score_answer(parse_structured("ANSWER: 14.1%"), item, 0.01) == (True, True)
    ratio = _item(
        2, "ACME", "dev", 0, answer="0.141", answer_type="number", metadata={"answer_text": "14.1%"}
    )
    assert matrix.score_answer(parse_structured("ANSWER: 14.1%"), ratio, 0.01) == (True, True)


def test_anthropic_rejects_temperature_with_top_p_and_bad_loopback() -> None:
    with pytest.raises(ValidationError, match="not both"):
        Arm(label="a", provider="anthropic", model="m", temperature=0.0, top_p=0.9)
    with pytest.raises(ValueError, match="HTTPS"):
        AnthropicClient("http://localhost.evil.test/v1", "k")
    client = AnthropicClient("http://localhost:8080/v1", "k")
    asyncio.run(client.close())


def test_anthropic_gives_up_without_waiting_after_last_attempt() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(529, headers={"retry-after": "60"})

    async def call() -> Completion:
        client = AnthropicClient(
            "https://a.test/v1", "k", max_attempts=1, transport=httpx.MockTransport(handler)
        )
        try:
            return await asyncio.wait_for(
                client.complete(GenerationConfig(model="m"), [{"role": "user", "content": "q"}]),
                timeout=5,
            )
        finally:
            await client.close()

    result = asyncio.run(call())
    assert result.error == "http_529" and calls == 1


def test_read_only_checkpoint_does_not_truncate(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    path.write_text('{"key": "a"}\n{"key": "b"')
    assert set(Checkpoint(path, repair=False).records) == {"a"}
    assert path.read_text().endswith('{"key": "b"')
    Checkpoint(path)
    assert path.read_text() == '{"key": "a"}\n'
