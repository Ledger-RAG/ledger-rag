"""The service benchmark job: what it would start, what it would cost, what it would run."""

from pathlib import Path

import pytest

from compute import service_bench
from ledger_rag.core.config import Settings
from ledger_rag.evaluation.benchmarks import service
from ledger_rag.evaluation.models import load


def test_dry_run_prints_a_ceiling_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("a dry run must not start anything")

    monkeypatch.setattr(service_bench.run, "spawn", forbidden)
    monkeypatch.setattr(service_bench.run, "remote", forbidden)
    assert service_bench.dry_run(["--dry-run", "--models", "qwen3.5-4b,phi-4-mini"]) == 0
    printed = capsys.readouterr().out
    total = sum(service_bench.ceiling_usd(load(m).gpu) for m in ("qwen3.5-4b", "phi-4-mini"))
    assert f"cost ceiling: ${total:.2f}" in printed
    # An hour of one L40S, four cores and 32 GiB at the pinned list rates.
    assert service_bench.ceiling_usd("L40S") == 2.44


@pytest.mark.parametrize(
    "argv",
    [
        ["--split", "test"],
        ["--datasets", "unknown"],
        ["--datasets", "financebench", "--split", "dev"],
        ["--settings", "open"],
    ],
)
def test_bad_plans_are_refused(argv: list[str]) -> None:
    assert service_bench.dry_run(["--dry-run", *argv]) == 2


def test_job_arguments_are_accepted_by_the_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load("qwen3.5-4b").manifest()
    _, options = service_bench.plan("qwen3.5-4b", "t2-ragbench-finqa", "retrieved", 5, "", False)
    recorded = {"model": "org/embed", "revision": "0" * 40, "runtime": "st", "dimensions": 2048}
    for name, value in service_bench.engine_env(spec, options, recorded).items():
        monkeypatch.setenv(name, value)
    output = tmp_path / "run.json"
    argv = service_bench.benchmark_argv(spec, "t2-ragbench-finqa", "retrieved", options, output)
    args = service.parse_args(argv)
    settings = service.build_settings(args)
    assert isinstance(settings, Settings)
    assert args.qdrant_url == service.IN_PROCESS and not args.resume
    assert settings.retrieval_backend == "qdrant" and settings.embedding_dimensions == 2048
    assert settings.llm_extra_body == spec["modes"]["off"]["extra_body"]
    assert settings.llm_tool_mode == "prompted" and settings.embedding_model == "org/embed"
    Path(f"{output}.progress.jsonl").write_text("{}\n")
    resumed = service_bench.benchmark_argv(spec, "t2-ragbench-finqa", "retrieved", options, output)
    assert "--resume" in resumed
