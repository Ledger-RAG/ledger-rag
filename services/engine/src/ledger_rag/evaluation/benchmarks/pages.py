"""Does search find the page that holds the answer? T2-RAGBench and FinanceBench.

No model answers anything here, so whole datasets are cheap to measure. The commands and
options are those of the FinQA benchmark, on another dataset's pages and questions::

    python -m ledger_rag.evaluation.benchmarks.pages texts --dataset financebench \
        --distractors data/edgar/distractors.jsonl --output financebench.jsonl.gz
    python -m ledger_rag.evaluation.benchmarks.pages ingest --dataset financebench ...
    python -m ledger_rag.evaluation.benchmarks.pages retrieval --dataset financebench \
        --configs dense hybrid service --output report.json

The ``service`` configuration is ``RagService.retrieve``: hybrid search plus the planner,
which knows the companies of the indexed documents. An embedding model may have been trained
on FinQA or TAT-QA pages; FinanceBench is the check that a gain carries over.
"""

import argparse
import asyncio
import gzip
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ledger_rag.core.models import Hit, Principal, QueryRequest
from ledger_rag.evaluation.benchmarks import finqa, service
from ledger_rag.evaluation.evidence import text_key
from ledger_rag.evaluation.uncertainty import latency, paired_cluster_difference, summarize_rows
from ledger_rag.generation.providers import make_provider
from ledger_rag.ingestion.bulk import ingest_documents, jsonl_documents
from ledger_rag.ingestion.chunking import chunk_document, contextual_text
from ledger_rag.orchestration.service import RagService
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.qdrant import QdrantRetriever

KS = (1, 3, 5, 10)
SERVICE = "service"


def load(args: argparse.Namespace) -> tuple[service.Workload, Principal]:
    split = args.dataset_split or (
        service.T2_DATASETS[args.dataset][1][0] if args.dataset in service.T2_DATASETS else ""
    )
    workload = service.load_workload(
        argparse.Namespace(
            golden=None,
            dataset=args.dataset,
            split=split,
            setting="retrieved",
            data_root=args.data_root,
        )
    )
    groups: set[str] = set()
    if args.distractors:
        for document in jsonl_documents(args.distractors):
            workload.documents.append(document.model_copy(update={"tenant_id": service.TENANT}))
            groups.update(document.allowed_groups)
    if args.limit:
        workload.cases = workload.cases[: args.limit]
    who = Principal(subject="pages-bench", tenant_id=service.TENANT, groups=sorted(groups))
    return workload, who


class _Asked(MemoryRetriever):
    """Finds nothing and remembers what the planner searched for."""

    def __init__(self) -> None:
        super().__init__()
        self.questions: list[str] = []

    async def search(self, query: QueryRequest, principal: Principal) -> list[Hit]:
        self.questions.append(query.question)
        return []


async def planned_questions(
    args: argparse.Namespace, workload: service.Workload, who: Principal
) -> list[str]:
    """The questions as the service searches them: rewritten, or split into parts."""
    settings = finqa.bench_settings(args, provider="extractive")
    asked, provider = _Asked(), make_provider(settings)
    for document in workload.documents:
        # One chunk names the document's company; the rest would only take time.
        await asked.upsert(chunk_document(document, profile=args.chunk_profile)[:1])
    rag = RagService(settings, asked, provider)
    try:
        if rag.planner.corpus is not None:
            await rag.planner.corpus.gazetteer(who, wait_seconds=300)
        for case in workload.cases:
            await rag.retrieve(QueryRequest(question=case.question, top_k=10), who)
    finally:
        await rag.close()
        await provider.close()
    return asked.questions


def write_texts(
    workload: service.Workload, profile: Any, output: Path, planned: Sequence[str] = ()
) -> dict[str, Any]:
    rows = {}
    for document in workload.documents:
        for chunk in chunk_document(document, profile=profile):
            text = contextual_text(chunk)
            rows[text_key(text)] = {"kind": "doc", "text": text}
    for question in [*(case.question for case in workload.cases), *planned]:
        rows[text_key(question)] = {"kind": "query", "text": question}
    with gzip.open(output, "wt") as out:
        for key, row in rows.items():
            out.write(json.dumps({"key": key, **row}) + "\n")
    return {"texts": len(rows)}


def page_metrics(hits: Sequence[Hit], gold: Sequence[str]) -> dict[str, float | None]:
    pages = list(dict.fromkeys(hit.chunk.document_id for hit in hits))
    rank = next((place for place, page in enumerate(pages, 1) if page in gold), None)
    metrics: dict[str, float | None] = {
        f"page_recall@{k}": float(rank is not None and rank <= k) for k in KS
    }
    for k in (3, 10):
        metrics[f"page_mrr@{k}"] = 1 / rank if rank is not None and rank <= k else 0.0
    return metrics


async def _through_service(
    args: argparse.Namespace, queries: list[tuple[QueryRequest, Principal]], label: str
) -> list[tuple[list[Hit], float]]:
    """The product's own retrieval, planner included; no answer is generated."""
    settings = finqa.bench_settings(args, provider="extractive")
    provider = make_provider(settings)
    store = QdrantRetriever(settings)
    rag = RagService(settings, store, provider)
    limit = asyncio.Semaphore(args.retrieval_concurrency)
    # Names are read once, in the background; a benchmark waits for them.
    if rag.planner.corpus is not None and queries:
        await rag.planner.corpus.gazetteer(queries[0][1], wait_seconds=300)

    async def one(query: QueryRequest, who: Principal) -> tuple[list[Hit], float]:
        async with limit:
            started = time.perf_counter()
            hits, _ = await rag.retrieve(query, who)
            return hits, (time.perf_counter() - started) * 1000

    try:
        return list(await asyncio.gather(*(one(query, who) for query, who in queries)))
    finally:
        await rag.close()
        await store.close()
        await provider.close()
        print(label, file=sys.stderr)


async def retrieval(
    args: argparse.Namespace, workload: service.Workload, who: Principal
) -> dict[str, Any]:
    clusters = {case.id: case.cluster for case in workload.cases}
    queries = [(QueryRequest(question=c.question, top_k=10), who) for c in workload.cases]
    arms: dict[str, Any] = {}
    values: dict[str, dict[str, dict[str, float | None]]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for config in args.configs:
        if config == SERVICE:
            name = config
            outcomes = await _through_service(args, queries, name)
        else:
            fusion, rerank, name = finqa.arm_name(config)
            outcomes = await finqa.search_all(args, fusion, rerank, queries, name)
        rows = [
            page_metrics(hits, case.gold_documents)
            for case, (hits, _) in zip(workload.cases, outcomes, strict=True)
        ]
        values[name] = {case.id: row for case, row in zip(workload.cases, rows, strict=True)}
        records[name] = [
            {"id": case.id, "pages": list(dict.fromkeys(hit.chunk.document_id for hit in hits))}
            for case, (hits, _) in zip(workload.cases, outcomes, strict=True)
        ]
        arms[name] = {
            "metrics": summarize_rows(rows, list(clusters.values()), seed=args.seed),
            "latency": latency([elapsed for _, elapsed in outcomes]),
        }
        print(name, {k: v["mean"] for k, v in arms[name]["metrics"].items()}, file=sys.stderr)
    base = "hybrid" if "hybrid" in values else next(iter(values))
    differences = {
        f"{name} - {base}": {
            metric: paired_cluster_difference(
                {key: row[metric] or 0.0 for key, row in values[base].items()},
                {key: row[metric] or 0.0 for key, row in values[name].items()},
                clusters,
                seed=args.seed,
            )
            for metric in ("page_recall@5", "page_mrr@3")
        }
        for name in values
        if name != base
    }
    return {"arms": arms, "paired_differences": differences, "records": records}


def build_parser() -> argparse.ArgumentParser:
    parser = finqa.build_parser()
    parser.description = __doc__.split("\n\n")[0]
    parser.add_argument("--dataset", choices=service.DATASETS, required=True)
    parser.add_argument("--dataset-split", choices=("dev", "test", "turn_0"), default="")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command not in {"texts", "ingest", "retrieval"}:
        parser.error("pages has the commands texts, ingest and retrieval")
    if args.dataset_split == "test" and not args.unseal_test:
        parser.error("the test split is sealed; pass --unseal-test after configuration freeze")
    configs = args.configs
    args.configs = [config for config in configs if config != SERVICE]
    finqa.validate_args(parser, args)
    args.configs = configs


async def execute(args: argparse.Namespace) -> dict[str, Any]:
    workload, who = load(args)
    result: dict[str, Any] = {
        "dataset": {
            "name": workload.name,
            "split": workload.split,
            "sha256": workload.sha256,
            "questions": len(workload.cases),
            "documents": len(workload.documents),
        },
        "embedding_model": args.embedding_model,
        "embedding_revision": args.embedding_revision or None,
        "chunk_profile": args.chunk_profile,
        "quantization": args.quantization,
        "ann_strategy": args.ann_strategy,
        "hnsw_ef": args.hnsw_ef,
        "rrf_k": args.rrf_k,
        "dense_weight": args.dense_weight,
    }
    if args.command == "texts":
        planned = await planned_questions(args, workload, who)
        result["texts"] = write_texts(workload, args.chunk_profile, args.output, planned)
    elif args.command == "ingest":
        store = QdrantRetriever(finqa.bench_settings(args))
        try:
            await store.create_empty_collection()
            done = await ingest_documents(
                workload.documents,
                store,
                tenant_id=service.TENANT,
                chunk_profile=args.chunk_profile,
            )
        finally:
            await store.close()
        result["ingest"] = {"chunks": done.chunks, "seconds": done.seconds}
    else:
        result["retrieval"] = await retrieval(args, workload, who)
    return result


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    result = asyncio.run(execute(args))
    brief = {key: value for key, value in result.items() if key != "retrieval"}
    print(json.dumps(brief, indent=2))
    if args.output and args.command != "texts":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
