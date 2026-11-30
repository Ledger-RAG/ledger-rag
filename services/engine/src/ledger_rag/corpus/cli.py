"""Corpus pipeline CLI (``python -m ledger_rag.corpus``).

    plan     <corpus>                 gates only: source, access policy, documents, chunks
    diff     <corpus> [--base NAME]   added/modified/deleted/unchanged vs. the serving build
    build    <corpus> [--promote] [--base NAME|serving]
                                      new build collection (incremental with --base),
                                      readback gates, build record; --promote runs the
                                      spec's [gate] first when it has one
    gate     <corpus> <build_id>      run the retrieval-quality gate, no alias change
    status   <corpus>                 serving build and every build's status
    promote  <corpus> <build_id> | --collection NAME [--adopt]
                                      gated by the spec's [gate] when it has one
    rollback <corpus> [--to BUILD]    serve the previous (or the named) verified build
    prune    <corpus> --yes           delete non-serving builds beyond keep_builds

``build`` embeds through the configured endpoint (LEDGER_EMBEDDING_*); bulk GPU builds
run on Modal (``compute/ingestion.py``) with the same pipeline. Run through
``ledgerctl run`` so Qdrant and embedding credentials are present.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from ledger_rag.core.config import Settings
from ledger_rag.corpus.index import IndexRegistry, PromotionError
from ledger_rag.corpus.pipeline import BuildRejected, build, plan, store_settings
from ledger_rag.corpus.promotion import (
    GateRejected,
    GoldenSet,
    diff_documents,
    load_golden,
    promote_gated,
    run_gate,
)
from ledger_rag.corpus.sources import SourceError, load_documents
from ledger_rag.corpus.spec import CorpusSpec, load_spec, new_build_id, spec_path
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError


def _root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "config" / "corpora").is_dir():
            return candidate
    return Path.cwd()


def _registry(settings: Settings) -> IndexRegistry:
    key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return IndexRegistry(AsyncQdrantClient(url=settings.qdrant_url, api_key=key))


def _print(payload: Any) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=True, default=str)
    print()


async def _plan(spec: CorpusSpec, data_root: Path) -> int:
    planned = plan(spec, load_documents(spec, data_root))
    _print(
        {
            "corpus": spec.id,
            "documents": len(planned.documents),
            "chunks": planned.chunk_count,
            "passed": planned.passed,
            "reports": [report.summary() for report in planned.reports],
        }
    )
    return 0 if planned.passed else 1


def _golden(spec: CorpusSpec, data_root: Path) -> tuple[GoldenSet, str] | None:
    if spec.gate is None:
        return None
    path = (data_root / spec.gate.golden).resolve()
    if not path.is_relative_to(data_root.resolve()) or not path.is_file():
        raise PromotionError(f"Golden set {spec.gate.golden} was not found in the data root")
    return load_golden(path)


async def _serving_store(
    settings: Settings, spec: CorpusSpec
) -> tuple[QdrantRetriever, str | None]:
    """A retriever reading the serving alias, and the collection it points at."""
    current = await _registry(settings).current(spec.index.alias)
    return QdrantRetriever(store_settings(settings, spec, spec.index.alias)), current


async def _resolve_base(spec: CorpusSpec, settings: Settings, base: str) -> str:
    if base != "serving":
        return base
    current = await _registry(settings).current(spec.index.alias)
    if current is None:
        raise PromotionError(f"{spec.index.alias!r} is not serving a build to diff against")
    return current


async def _diff(spec: CorpusSpec, data_root: Path, args: argparse.Namespace) -> int:
    from ledger_rag.core.config import get_settings

    settings = get_settings()
    base = await _resolve_base(spec, settings, args.base)
    planned = plan(spec, load_documents(spec, data_root))
    store = QdrantRetriever(store_settings(settings, spec, base))
    try:
        index, acls = await store.chunk_index(base, spec.tenant)
    finally:
        await store.close()
    diff = diff_documents(
        planned.documents, index, base_acl=acls, profile=spec.processing.chunk_profile
    )
    _print({"corpus": spec.id, "base": base, "changed": diff.changed, **diff.summary()})
    return 0


async def _gate(spec: CorpusSpec, data_root: Path, args: argparse.Namespace) -> int:
    from ledger_rag.core.config import get_settings

    golden = _golden(spec, data_root)
    if golden is None or spec.gate is None:
        raise PromotionError(f"{spec.id!r} defines no [gate]")
    settings = get_settings()
    candidate = QdrantRetriever(
        store_settings(settings, spec, spec.build_collection(args.build_id))
    )
    serving, current = await _serving_store(settings, spec)
    try:
        report = await run_gate(
            spec.gate,
            golden[0],
            candidate,
            serving if current else None,
            golden_sha256=golden[1],
        )
    finally:
        await candidate.close()
        await serving.close()
    _print({"corpus": spec.id, "build_id": args.build_id, **report.summary()})
    return 0 if report.passed else 1


async def _promote(spec: CorpusSpec, data_root: Path, args: argparse.Namespace) -> int:
    from ledger_rag.core.config import get_settings

    settings = get_settings()
    registry = _registry(settings)
    collection = args.collection or spec.build_collection(args.build_id)
    if spec.gate is None:
        previous = await registry.promote(spec.index.alias, collection, adopt=args.adopt)
        _print({"alias": spec.index.alias, "serving": collection, "previous": previous})
        return 0
    golden = _golden(spec, data_root)
    assert golden is not None
    candidate = QdrantRetriever(store_settings(settings, spec, collection))
    serving, current = await _serving_store(settings, spec)
    try:
        previous, report = await promote_gated(
            registry,
            spec,
            collection,
            golden=golden[0],
            golden_sha256=golden[1],
            candidate=candidate,
            baseline=serving if current else None,
            adopt=args.adopt,
        )
    except GateRejected as exc:
        _print({"alias": spec.index.alias, "error": str(exc), "gate": exc.report.summary()})
        return 1
    finally:
        await candidate.close()
        await serving.close()
    _print(
        {
            "alias": spec.index.alias,
            "serving": collection,
            "previous": previous,
            "gate": report.summary(),
        }
    )
    return 0


async def _build(spec: CorpusSpec, data_root: Path, args: argparse.Namespace) -> int:
    from ledger_rag.core.config import get_settings

    planned = plan(spec, load_documents(spec, data_root))
    build_id = args.build_id or new_build_id()
    settings = store_settings(get_settings(), spec, spec.build_collection(build_id))
    store = QdrantRetriever(settings)
    registry = _registry(settings)
    golden = _golden(spec, data_root) if args.promote else None
    serving, current = (None, None)
    if golden is not None:
        serving, current = await _serving_store(settings, spec)
    try:
        base = await _resolve_base(spec, settings, args.base) if args.base else ""
        record = await build(
            planned,
            store,
            build_id=build_id,
            registry=registry,
            promote=args.promote,
            base=base,
            golden=golden,
            baseline=serving if current else None,
        )
    except BuildRejected as exc:
        _print({"corpus": spec.id, "build_id": build_id, "error": str(exc), "reports": exc.reports})
        return 1
    except GateRejected as exc:
        _print({"corpus": spec.id, "build_id": build_id, "error": str(exc),
                "gate": exc.report.summary()})  # fmt: skip
        return 1
    finally:
        await store.close()
        if serving is not None:
            await serving.close()
    _print(record)
    return 0


async def _admin(spec: CorpusSpec, args: argparse.Namespace) -> int:
    from ledger_rag.core.config import get_settings

    registry = _registry(get_settings())
    alias = spec.index.alias
    if args.command == "status":
        current = await registry.current(alias)
        builds = await registry.builds(alias)
        _print(
            {
                "corpus": spec.id,
                "alias": alias,
                "serving": current,
                "builds": [
                    {
                        "collection": b.collection,
                        "status": b.status,
                        "chunks": b.record.get("chunks"),
                        "finished_at": b.record.get("finished_at"),
                    }
                    for b in builds
                ],
            }
        )
    elif args.command == "rollback":
        _print({"alias": alias, "serving": await registry.rollback(alias, args.to)})
    elif args.command == "prune":
        if not args.yes:
            raise PromotionError("Pruning deletes collections; re-run with --yes")
        _print({"deleted": await registry.prune(alias, spec.index.keep_builds)})
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python -m ledger_rag.corpus", description=__doc__.split("\n\n")[0]
    )
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("plan", "diff", "build", "gate", "status", "promote", "rollback", "prune"):
        command = sub.add_parser(name)
        command.add_argument("corpus", help="config/corpora/<corpus>.toml or a spec path")
        if name in {"plan", "diff", "build", "gate", "promote"}:
            command.add_argument("--data-root", type=Path, default=Path("data"))
        if name in {"diff", "build"}:
            command.add_argument(
                "--base",
                default="serving" if name == "diff" else "",
                help="build collection (or 'serving') to diff against / reuse vectors from",
            )
        if name == "build":
            command.add_argument("--promote", action="store_true")
            command.add_argument("--build-id", default="")
        if name == "gate":
            command.add_argument("build_id")
        if name == "rollback":
            command.add_argument("--to", default="", help="build id or collection to serve")
        if name == "promote":
            command.add_argument("build_id", nargs="?", default="")
            command.add_argument("--collection", default="")
            command.add_argument(
                "--adopt", action="store_true", help="legacy index without a record"
            )
        if name == "prune":
            command.add_argument("--yes", action="store_true")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        spec = load_spec(spec_path(args.corpus, _root()))
        if args.command == "promote" and not (args.build_id or args.collection):
            raise PromotionError("Name a build id or --collection")
        if args.command == "plan":
            return asyncio.run(_plan(spec, args.data_root))
        if args.command == "diff":
            return asyncio.run(_diff(spec, args.data_root, args))
        if args.command == "build":
            return asyncio.run(_build(spec, args.data_root, args))
        if args.command == "gate":
            return asyncio.run(_gate(spec, args.data_root, args))
        if args.command == "promote":
            return asyncio.run(_promote(spec, args.data_root, args))
        return asyncio.run(_admin(spec, args))
    except (
        OSError,
        ValidationError,
        ValueError,
        SourceError,
        PromotionError,
        RetrievalError,
        RuntimeError,
    ) as exc:
        print(f"corpus: error: {type(exc).__name__}: {exc}"[:500], file=sys.stderr)
        return 1
