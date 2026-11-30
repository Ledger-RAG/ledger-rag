"""Multi-LLM benchmark matrix CLI.

    # Offline pipeline check (replay-gold fixture arms; spends nothing)
    uv run python -m ledger_rag.evaluation.matrix_cli run --dataset tatqa \\
        --arms evaluation/arms/matrix-fixture.json --run-dir reports/matrix/tatqa-dev

    # Measured arms: endpoints and keys come from ledgerctl-injected variables
    ledgerctl run -- uv run python -m ledger_rag.evaluation.matrix_cli run \\
        --dataset finqa --split dev --limit 200 --arms arms.json \\
        --run-dir reports/matrix/finqa-dev --max-new-calls 2000 --yes

    # Re-render the JSON artifact and leaderboard from a checkpoint (no calls)
    uv run python -m ledger_rag.evaluation.matrix_cli score --dataset finqa \\
        --arms arms.json --run-dir reports/matrix/finqa-dev

    # Dataset integrity and leakage audit
    uv run python -m ledger_rag.evaluation.matrix_cli audit --dataset tatqa

Held-out splits (``test``; FinanceBench ``open_source``) need ``--allow-test``.
Re-running ``run`` with the same ``--run-dir`` resumes from ``responses.jsonl``.
Network arms ask for confirmation unless ``--yes``; ``--dry-run`` prints the plan only.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ledger_rag.evaluation import matrix, models
from ledger_rag.evaluation.datasets import quality

EXIT_CONFIG = 2
EXIT_GATE = 1


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=matrix.DATASETS, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="FinQA raw dir or a normalized dir (default: <data-root>/<dataset>[/normalized])",
    )


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python -m ledger_rag.evaluation.matrix_cli", description=__doc__.split("\n\n")[0]
    )
    sub = root.add_subparsers(dest="command", required=True)
    for name, text in (("run", "run or resume a matrix"), ("score", "re-score a checkpoint")):
        command = sub.add_parser(name, help=text)
        _common(command)
        command.add_argument("--arms", type=Path, required=True, help="JSON arms file")
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--models-dir", type=Path, default=models.MODELS_DIR)
        command.add_argument("--limit", type=int, default=None, help="Seeded item sample")
        command.add_argument("--seed", type=int, default=None)
        command.add_argument("--abstention-probes", type=int, default=None)
        command.add_argument("--bootstrap-samples", type=int, default=None)
        command.add_argument(
            "--allow-test",
            action="store_true",
            help="Evaluate a held-out split once, with a configuration frozen on dev",
        )
        command.add_argument(
            "--groups",
            nargs="*",
            default=None,
            help="Retrieval principal groups (default: every group in the corpus)",
        )
    run = sub.choices["run"]
    run.add_argument("--retry-failed", action="store_true", help="Re-attempt failed responses")
    run.add_argument("--max-new-calls", type=int, default=None, help="Refuse larger runs")
    run.add_argument("--dry-run", action="store_true", help="Print the call plan and exit")
    run.add_argument("--yes", action="store_true", help="Skip the confirmation for paid calls")
    audit = sub.add_parser("audit", help="dataset integrity and leakage audit (all splits)")
    audit.add_argument("--dataset", choices=matrix.DATASETS, required=True)
    audit.add_argument("--data-root", type=Path, default=Path("data"))
    audit.add_argument("--dataset-dir", type=Path, default=None)
    audit.add_argument("--output", type=Path, default=None)
    return root


def _config(args: argparse.Namespace) -> matrix.MatrixConfig:
    return matrix.load_config(
        args.arms,
        args.models_dir,
        limit=args.limit,
        seed=args.seed,
        abstention_probes=args.abstention_probes,
        bootstrap_samples=args.bootstrap_samples,
        allow_test=args.allow_test or None,
        retry_failed=getattr(args, "retry_failed", False) or None,
        principal_groups=args.groups,
    )


def _warn_held_out(dataset: matrix.DatasetSplit) -> None:
    if dataset.held_out:
        banner = "!" * 78
        print(f"{banner}\n{matrix.HELD_OUT_WARNING}\n{banner}", file=sys.stderr)


def _brief(artifact: dict[str, Any]) -> str:
    parts = [
        f"{artifact['manifest']['dataset']['name']}/{artifact['manifest']['dataset']['split']}",
        f"evidence={artifact['evidence']}",
    ]
    for label, summary in artifact["arms"].items():
        exact = (summary["metrics"].get("exact") or {}).get("mean")
        parts.append(f"{label}:exact={exact} fail={summary['failures']['count']}")
    return " ".join(parts)


def _run(args: argparse.Namespace) -> int:
    config = _config(args)
    dataset = matrix.load_dataset(
        args.dataset, args.split, data_root=args.data_root, dataset_dir=args.dataset_dir
    )
    matrix.check_split(dataset, config.allow_test)
    _warn_held_out(dataset)
    if args.dry_run:
        tasks = matrix.plan_tasks(dataset, config)
        checkpoint = matrix.Checkpoint(args.run_dir / "responses.jsonl", repair=False)
        contexts = matrix.ContextBuilder(dataset, config.principal_groups, config.seed)
        plan, _ = asyncio.run(
            matrix.plan_run(config, dataset, tasks, checkpoint, contexts, os.environ)
        )
        print(json.dumps({"tasks": len(tasks), "new_calls": plan}, indent=2))
        return 0

    def confirm(plan: dict[str, int]) -> None:
        print(f"New calls per arm: {json.dumps(plan, sort_keys=True)}", file=sys.stderr)
        paid = sum(
            plan[arm.label] for arm in config.arms if arm.provider in matrix.METERED_PROVIDERS
        )
        if paid and not args.yes:
            if not sys.stdin.isatty():
                raise ValueError("Metered calls need --yes in non-interactive runs")
            reply = input(f"{paid} metered API calls will be made. Continue? [y/N] ")
            if reply.strip().lower() not in {"y", "yes"}:
                raise KeyboardInterrupt

    artifact = asyncio.run(
        matrix.run_matrix(
            config,
            dataset,
            args.run_dir,
            environ=os.environ,
            max_new_calls=args.max_new_calls,
            on_plan=confirm,
        )
    )
    json_path, markdown_path = matrix.write_outputs(artifact, args.run_dir)
    print(_brief(artifact), file=sys.stderr)
    print(json.dumps({"artifact": str(json_path), "leaderboard": str(markdown_path)}))
    return 0


def _score(args: argparse.Namespace) -> int:
    config = _config(args)
    dataset = matrix.load_dataset(
        args.dataset, args.split, data_root=args.data_root, dataset_dir=args.dataset_dir
    )
    matrix.check_split(dataset, config.allow_test)
    _warn_held_out(dataset)
    checkpoint_path = args.run_dir / "responses.jsonl"
    if not checkpoint_path.is_file():
        raise ValueError("No responses.jsonl in the run directory")
    tasks = matrix.plan_tasks(dataset, config)
    contexts = matrix.ContextBuilder(dataset, config.principal_groups, config.seed)
    artifact = matrix.build_artifact(
        config,
        dataset,
        tasks,
        matrix.Checkpoint(checkpoint_path, repair=False).records,
        contexts.groups,
    )
    json_path, markdown_path = matrix.write_outputs(artifact, args.run_dir)
    print(_brief(artifact), file=sys.stderr)
    print(json.dumps({"artifact": str(json_path), "leaderboard": str(markdown_path)}))
    return 0


def _audit(args: argparse.Namespace) -> int:
    # Leakage needs every split, so the audit always reads all of them.
    if args.dataset == "finqa":
        directory = args.dataset_dir or args.data_root / "finqa"
        paths = [directory / f"{split}.json" for split in quality.FINQA_SPLITS]
        paths = [path for path in paths if path.is_file()]
        if not paths:
            raise ValueError("No FinQA split files found; fetch finqa first")
        documents, items = quality.finqa_build(
            {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}
        )
    else:
        directory = args.dataset_dir or args.data_root / args.dataset / "normalized"
        paths = [directory / "documents.jsonl", directory / "questions.jsonl"]
        if not all(path.is_file() for path in paths):
            raise ValueError(f"{args.dataset} is not normalized; run the dataset build first")
        documents, items = quality.load_normalized(directory)
    report = quality.audit(documents, items)
    report["files_sha256"] = {path.name: matrix.file_sha256(path) for path in paths}
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n")
    print(serialized)
    return 0 if report["passed"] else EXIT_GATE


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "score":
            return _score(args)
        return _audit(args)
    except matrix.HeldOutSplitError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except KeyboardInterrupt:
        print("Aborted; completed responses are checkpointed.", file=sys.stderr)
        return EXIT_GATE
    except (ValueError, OSError, ValidationError) as exc:
        # Messages are our own; validation errors never echo input values or secrets.
        detail = (
            "; ".join(str(error["msg"]) for error in exc.errors())
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        print(
            f"Matrix configuration/data failure ({type(exc).__name__}): {detail}", file=sys.stderr
        )
        return EXIT_CONFIG


if __name__ == "__main__":
    raise SystemExit(main())
