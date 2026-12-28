"""Index and search benchmarks on a clean Linux machine: accuracy, latency and memory.

Each arm gets its own container with the pinned Qdrant release, the vectors recorded by
``compute/retrieval_lab.py`` and the production ingestion and retriever, so arms neither
share memory nor compete for a CPU. No GPU, no secrets, only public benchmark text.

    ledgerctl modal -- run compute/search_bench.py --vectors finqa_large_v1/gte-modernbert \\
        --indexes none,scalar,binary,turbo8,turbo4,turbo2,turbo1 --filings validate

With ``--filings validate,test,train`` the index also holds every 10-K of 2020.

Reports go to ``/lab/search/<vectors>/<index>.json`` on the ``ledger-lab`` volume.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import modal

LAB = Path("/lab")
QDRANT_VERSION = "1.20.0"
QDRANT_SHA256 = "b03a64616a1f41ddab78b480a318466541765f19835318113b1821cbea8df52c"
QDRANT_URL = (
    f"https://github.com/qdrant/qdrant/releases/download/v{QDRANT_VERSION}/"
    "qdrant-x86_64-unknown-linux-musl.tar.gz"
)
QDRANT, REPLAY = "http://127.0.0.1:6333", "http://127.0.0.1:9100"
COLLECTION = "bench"
CPUS, MEMORY_MB = 4, 16_384

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .run_commands(
        f"curl -sSfL -o /tmp/qdrant.tar.gz {QDRANT_URL}",
        f"echo '{QDRANT_SHA256}  /tmp/qdrant.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/qdrant.tar.gz -C /usr/local/bin qdrant",
    )
    .uv_pip_install(requirements=[str(Path(__file__).with_name("requirements") / "engine.txt")])
    .add_local_python_source("ledger_rag")
)
app = modal.App("ledger-search-bench", image=image)
lab = modal.Volume.from_name("ledger-lab", create_if_missing=True)


def _wait(url: str, seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)


def _collection() -> dict[str, Any]:
    with urllib.request.urlopen(f"{QDRANT}/collections/{COLLECTION}", timeout=30) as reply:
        return dict(json.load(reply)["result"])


def _start_qdrant() -> subprocess.Popen[bytes]:
    server = subprocess.Popen(
        ["/usr/local/bin/qdrant"],
        cwd="/tmp/qdrant",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"QDRANT__TELEMETRY_DISABLED": "true", "PATH": "/usr/bin:/bin"},
    )
    _wait(f"{QDRANT}/readyz")
    return server


def _resume_optimizer() -> None:
    """After a restart pending optimizations wait ("grey") for a write; these change nothing."""
    for method, path, body in (
        ("PATCH", "", {"optimizers_config": {}}),
        ("POST", "/points/delete?wait=true", {"points": [str(uuid.UUID(int=0))]}),
    ):
        request = urllib.request.Request(
            f"{QDRANT}/collections/{COLLECTION}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=60):
            pass


def _settle(seconds: float = 5400) -> dict[str, Any]:
    """Wait until the index is built: searching earlier measures the build, not the index."""
    deadline, quiet, resumed = time.monotonic() + seconds, 0, float("-inf")
    while quiet < 5:
        info = _collection()
        quiet = quiet + 1 if info["status"] == "green" else 0
        # Each update restarts the optimizer, so give it time to finish before another.
        if info["status"] == "grey" and time.monotonic() - resumed > 60:
            _resume_optimizer()
            resumed = time.monotonic()
        if time.monotonic() > deadline:
            raise TimeoutError(f"Qdrant is still {info['status']} after {seconds:.0f} s")
        time.sleep(1)
    return info


def _memory(pid: int) -> dict[str, float]:
    """MiB: the whole process, and what Qdrant itself allocated (its files are not in that)."""
    with urllib.request.urlopen(f"{QDRANT}/metrics", timeout=30) as reply:
        lines = reply.read().decode().splitlines()
    found = {
        name.removesuffix("_bytes"): round(float(value) / 2**20, 1)
        for name, _, value in (line.partition(" ") for line in lines)
        if name.startswith("memory_") and name.endswith("_bytes")
    }
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            found["process_resident"] = round(int(line.split()[1]) / 1024, 1)
    return found


_shared: dict[str, Any] = {}  # Read by forked workers, so the vectors exist in memory once.


def _add_part(shard: int) -> list[tuple[str, str, str]]:
    """Index every ``shards``-th filing; returns ``(document, passage, text key)`` rows."""
    from ledger_rag.evaluation.benchmarks import finqa
    from ledger_rag.evaluation.datasets import edgar_corpus
    from ledger_rag.evaluation.evidence import text_key
    from ledger_rag.evaluation.replay import shorten
    from ledger_rag.ingestion.chunking import chunk_document, contextual_text
    from ledger_rag.retrieval.qdrant import QdrantRetriever

    args, recorded = _shared["args"], _shared["recorded"]
    rows: list[tuple[str, str, str]] = []

    async def index() -> None:
        store = QdrantRetriever(finqa.bench_settings(args))
        store._staging_collection = True  # Created by the parent process for this run only.
        batch: list[Any] = []

        async def flush() -> None:
            keys = [text_key(contextual_text(chunk)) for chunk in batch]
            vectors = shorten(recorded.take(keys), args.embedding_dimensions).tolist()
            found = {chunk.id: row for chunk, row in zip(batch, vectors, strict=True)}
            await store.append_staging(batch, dense=found)
            for chunk, key in zip(batch, keys, strict=True):
                rows.append((chunk.document_id, f"{chunk.document_id}#{chunk.ordinal}", key))
            batch.clear()

        try:
            for path in _shared["paths"]:
                for document in edgar_corpus.documents(path, finqa.TENANT, shard, args.shards):
                    for chunk in chunk_document(document, profile=args.chunk_profile):
                        batch.append(chunk)
                        if len(batch) == 256:
                            await flush()
            if batch:
                await flush()
        finally:
            await store.close()

    asyncio.run(index())
    return rows


def _add_filings(
    args: Any, recorded: Any, options: dict[str, Any], distractors: Path
) -> dict[str, str]:
    """Add whole years of 10-K filings from several processes, as a large first load would be.

    Leaves a stub per document in ``distractors``: the questions only need to know that these
    documents exist, and parsing gigabytes again for every search setting measures nothing.
    """
    import multiprocessing

    from ledger_rag.core.models import Document
    from ledger_rag.evaluation.benchmarks import finqa
    from ledger_rag.evaluation.datasets import edgar_corpus
    from ledger_rag.evaluation.datasets.fetch import fetch_artifact

    chosen = [edgar_corpus.FILINGS[part] for part in options["filings"]]
    for filings in chosen:
        fetch_artifact(filings, distractors.parent)
    args.shards = options["cpus"]
    paths = [distractors.parent / filings.filename for filings in chosen]
    _shared.update(args=args, recorded=recorded, paths=paths)
    with multiprocessing.get_context("fork").Pool(args.shards) as pool:
        rows = [row for part in pool.map(_add_part, range(args.shards)) for row in part]
    with distractors.open("w") as out:
        for document in dict.fromkeys(row[0] for row in rows):
            stub = Document(
                id=document,
                tenant_id=finqa.TENANT,
                title="10-K",
                text="-",
                source="https://huggingface.co/datasets/eloukas/edgar-corpus",
                published_at=date(2020, 12, 31),
                allowed_groups=[edgar_corpus.GROUP],
            )
            out.write(stub.model_dump_json() + "\n")
    return {passage: key for _, passage, key in rows}


@app.function(
    cpu=(CPUS, CPUS),
    memory=MEMORY_MB,
    timeout=45 * 60,
    max_containers=10,
    volumes={str(LAB): lab},
)
def arm(vectors: str, index: str, options: dict[str, Any]) -> dict[str, Any]:
    """Build one index from recorded vectors, then search it with the dev questions."""
    from typing import get_args

    from ledger_rag.core.config import Quantization
    from ledger_rag.evaluation.benchmarks import finqa, pages
    from ledger_rag.evaluation.datasets.fetch import fetch_verified
    from ledger_rag.evaluation.evidence import text_key
    from ledger_rag.evaluation.replay import Recorded, neighbour_recall
    from ledger_rag.ingestion.chunking import contextual_text

    data = Path("/tmp/data")
    fetch_verified("finqa", data / "finqa")
    # "finqa_v1+edgar_v1/gte-modernbert": the texts of both recordings, by one model.
    names, _, model = vectors.partition("/")
    recorded_paths = [LAB / "vectors" / name / f"{model}.npz" for name in names.split("+")]
    recorded = Recorded(recorded_paths, "vectors")
    dimensions = options["dimensions"] or recorded.meta["dimensions"]
    dataset = options["dataset"]
    bench = finqa if dataset == "finqa" else pages
    chosen = (
        ["--quantization", index] if index in get_args(Quantization) else ["--ann-strategy", index]
    )
    if dataset != "finqa":
        chosen += ["--dataset", dataset, "--data-root", str(data)]
    common = [
        "--data", str(data / "finqa"),
        "--qdrant-url", QDRANT,
        "--collection", COLLECTION,
        "--embedding-url", f"{REPLAY}/v1",
        "--embedding-model", recorded.meta["model"],
        "--embedding-revision", recorded.meta["revision"],
        "--embedding-dimensions", str(dimensions),
        "--chunk-profile", options["chunk_profile"],
        *chosen,
    ]  # fmt: skip
    distractors = data / "edgar" / "distractors.jsonl"
    if options["filings"]:
        common += ["--distractors", str(distractors)]

    def arguments(*argv: str) -> Any:
        parser = bench.build_parser()
        args = parser.parse_args([*argv, *common])
        bench.validate_args(parser, args)
        return args

    def run(*argv: str) -> dict[str, Any]:
        return asyncio.run(bench.execute(arguments(*argv)))

    Path("/tmp/qdrant").mkdir()
    server = _start_qdrant()
    replay = subprocess.Popen(
        [
            sys.executable, "-m", "ledger_rag.evaluation.replay",
            "--vectors", *map(str, recorded_paths),
            *(["--scores", *(str(LAB / "scores" / f"{s}.npz") for s in options["scores"])]
              if options["scores"] else []),
        ]
    )  # fmt: skip
    _wait(f"{REPLAY}/health")
    started = time.perf_counter()
    if options["filings"]:
        distractors.parent.mkdir(parents=True)
        distractors.touch()
    ingest = run("ingest")["ingest"]
    filings: dict[str, str] = {}
    if options["filings"]:
        filings = _add_filings(arguments("ingest"), recorded, options, distractors)
        ingest |= {"chunks": ingest["chunks"] + len(filings)}
        ingest |= {"seconds": round(time.perf_counter() - started, 1)}
    _settle()
    indexed = round(time.perf_counter() - started, 1)
    # A restart drops build-time memory, as after any deployment.
    server.terminate()
    server.wait(60)
    server = _start_qdrant()
    info = _settle()
    corpus, cases = finqa.load(data / "finqa")
    corpus.chunk_profile = options["chunk_profile"]
    passages = {
        f"{chunk.document_id}#{chunk.ordinal}": text_key(contextual_text(chunk))
        for document_id in (corpus.documents if dataset == "finqa" else ())
        for chunk in corpus.evidence(document_id).chunks
    } | filings
    questions = {case.id: text_key(case.question) for case in cases}
    # Every point counts: a passage that repeats verbatim takes several of the nearest places.
    indexed_keys = list(passages.values())
    searches: dict[str, Any] = {}
    memory: dict[str, float] = {}
    for variant in options["variants"]:  # Search settings need no new index.
        report = run(
            "retrieval",
            "--configs", *options["configs"],
            "--scopes", *options["scopes"],
            "--retrieval-concurrency", str(options["concurrency"]),
            *shlex.split(variant),
        )  # fmt: skip
        memory = memory or _memory(server.pid)
        records = report["retrieval"]["records"]
        if dense := records.get("dense/global"):
            found = {questions[row["id"]]: [passages[hit] for hit in row["hits"]] for row in dense}
            report["neighbour_recall@10"] = round(
                neighbour_recall(recorded, indexed_keys, found, dimensions=dimensions), 4
            )
        searches[variant] = report
    size = {
        name: round(
            sum(f.stat().st_size for f in Path("/tmp/qdrant/storage").rglob("*") if name in str(f))
            / 2**20,
            1,
        )
        for name in ("vector_storage-dense", "quantized", "vector_index-dense")
    }
    summary = {
        "vectors": vectors,
        "index": index,
        "dimensions": dimensions,
        "dataset": dataset,
        "memory_mb": memory,
        "files_mb": size,
        "seconds": indexed,
        "collection": {k: info[k] for k in ("points_count", "indexed_vectors_count")},
        "machine": {"cpus": options["cpus"], "qdrant": QDRANT_VERSION},
    }
    replay.terminate()
    server.terminate()
    shutil.rmtree("/tmp/qdrant", ignore_errors=True)
    target = LAB / "search" / vectors / f"{index}{options['suffix']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    full = {**summary, "model": recorded.meta, "ingest": ingest, "searches": searches}
    target.write_text(json.dumps(full))
    lab.commit()
    shown = ("evidence_recall@5", "evidence_recall@10", "page_recall@3", "page_recall@5")
    return summary | {
        "searches": {
            variant: {
                "neighbour_recall@10": report.get("neighbour_recall@10"),
                "arms": {
                    name: {
                        **{
                            metric: result["metrics"][metric]["mean"]
                            for metric in (*shown, "page_mrr@3", "page_mrr@10")
                            if metric in result["metrics"]
                        },
                        "p50_ms": result["latency"]["p50_ms"],
                        "p95_ms": result["latency"]["p95_ms"],
                    }
                    for name, result in report["retrieval"]["arms"].items()
                },
            }
            for variant, report in searches.items()
        }
    }


@app.function(cpu=(8, 8), memory=16_384, timeout=45 * 60, volumes={str(LAB): lab})
def filing_texts(part: str, shards: int) -> dict[str, int]:
    """What an index of these filings embeds, as input files for ``retrieval_lab.py``."""
    from concurrent.futures import ProcessPoolExecutor

    from ledger_rag.evaluation.datasets import edgar_corpus
    from ledger_rag.evaluation.datasets.fetch import fetch_artifact

    fetch_artifact(edgar_corpus.FILINGS[part], Path("/tmp/edgar"))
    source = Path("/tmp/edgar") / edgar_corpus.FILINGS[part].filename
    names = [f"edgar_{part}_{shard}" for shard in range(shards)]
    outputs = [LAB / "texts" / f"{name}.jsonl.gz" for name in names]
    with ProcessPoolExecutor(8) as pool:
        counts = pool.map(
            edgar_corpus.write_texts, [source] * shards, outputs, range(shards), [shards] * shards
        )
    result = dict(zip(names, counts, strict=True))
    lab.commit()
    return result


@app.local_entrypoint()
def corpus(part: str = "train", shards: int = 8) -> None:
    print(json.dumps(filing_texts.remote(part, shards)))


@app.local_entrypoint()
def main(
    vectors: str,
    indexes: str = "none",
    configs: str = "sparse,dense,hybrid",
    scopes: str = "company,global",
    scores: str = "",
    chunk_profile: str = "v1",
    concurrency: int = 1,
    filings: str = "",
    dimensions: int = 0,
    cpus: int = CPUS,
    memory_gib: int = MEMORY_MB // 1024,
    hours: float = 0.75,
    suffix: str = "",
    dataset: str = "finqa",
    variants: str = "",
) -> None:
    options = {
        "dataset": dataset,
        "variants": [variant.strip() for variant in variants.split("|")],
        "configs": configs.split(","),
        "scopes": scopes.split(","),
        "scores": [name for name in scores.split(",") if name],
        "chunk_profile": chunk_profile,
        "concurrency": concurrency,
        "filings": [part for part in filings.split(",") if part],
        "dimensions": dimensions,
        "cpus": cpus,
        "suffix": suffix,
    }
    sized = arm.with_options(cpu=(cpus, cpus), memory=memory_gib * 1024, timeout=int(hours * 3600))
    calls = [
        (name, index, sized.spawn(name, index, options))
        for name in vectors.split(",")
        for index in indexes.split(",")
    ]
    failed = []
    for name, index, call in calls:
        try:
            print(json.dumps(call.get()))
        except Exception as exc:  # one arm must not hide the others' results
            failed.append(f"{name}/{index}")
            print(json.dumps({"arm": failed[-1], "failed": f"{type(exc).__name__}: {exc}"[:400]}))
    if failed:
        raise SystemExit(f"failed: {failed}")
