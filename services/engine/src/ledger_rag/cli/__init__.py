"""``ledger``: set up, check, fill and question a local Ledger from the command line.

A thin layer over the engine's own settings, retriever and ``RagService``. Settings come
from ``LEDGER_*`` environment variables and, for this command only, an env file
(``.env`` by default; the environment wins). The API server never reads it by itself.
"""

import argparse
import asyncio
import logging
import os
import sys
from datetime import date
from pathlib import Path

import structlog
from dotenv import dotenv_values
from pydantic import ValidationError

from ledger_rag.cli import ask, doctor, ingest, init
from ledger_rag.core.config import Settings, unknown_env_names
from ledger_rag.core.models import Profile
from ledger_rag.generation.providers import ProviderError
from ledger_rag.observability.audit import AuditWriteError
from ledger_rag.retrieval.qdrant import RetrievalError


def load_settings(env_file: Path) -> Settings:
    present = env_file.is_file()
    names = dict(os.environ)
    if present:
        names.update(dict.fromkeys(dotenv_values(env_file), ""))
    for name, suggestion in unknown_env_names(names):
        hint = f"; did you mean {suggestion}?" if suggestion else ""
        print(f"warning: unknown setting {name} is ignored{hint}", file=sys.stderr)
    return Settings(_env_file=env_file if present else None)  # type: ignore[call-arg]


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="ledger", description="Local Ledger setup and use.")
    root.add_argument("--env-file", type=Path, default=Path(".env"))
    sub = root.add_subparsers(dest="command", required=True)

    command = sub.add_parser("init", help="write the env file (keys are never printed)")
    for flag in ("llm-base-url", "llm-model", "embedding-base-url", "embedding-model"):
        command.add_argument(f"--{flag}")
    command.add_argument("--embedding-dimensions", type=int, help="skip the probe")
    command.add_argument("--qdrant-url")
    command.add_argument("--force", action="store_true", help="overwrite the env file")

    sub.add_parser("doctor", help="check the model servers and the index")

    command = sub.add_parser("ingest", help="index files and folders")
    command.add_argument("paths", nargs="+", type=Path, metavar="PATH")
    command.add_argument("--company", help="company the documents are about")
    command.add_argument("--published", type=date.fromisoformat, help="YYYY-MM-DD")
    command.add_argument(
        "--group", action="append", dest="groups", help="restrict to this group (repeatable)"
    )
    command.add_argument("--tenant", help="default: LEDGER_DEMO_TENANT")
    command.add_argument("--manifest", type=Path, help="JSONL of per-file values")

    command = sub.add_parser("ask", help="answer one question as the single local user")
    command.add_argument("question")
    command.add_argument("--as-of", type=date.fromisoformat, help="publication cutoff")
    command.add_argument("--profile", choices=[p.value for p in Profile], default="chat")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "init":
            return init.run(args)
        settings = load_settings(args.env_file)
        command = {"doctor": doctor, "ingest": ingest, "ask": ask}[args.command]
        code: int = asyncio.run(command.run(settings, args))
        return code
    except ValidationError as exc:
        # Messages and field names only; the input may hold credentials.
        for error in exc.errors(include_input=False, include_url=False):
            field = ".".join(str(part) for part in error["loc"]) or "settings"
            print(f"ledger: error: {field}: {error['msg']}", file=sys.stderr)
    except (ValueError, OSError, RetrievalError, ProviderError, AuditWriteError) as exc:
        print(f"ledger: error: {exc}"[:600], file=sys.stderr)
    return 1


def entry_point() -> None:
    # Keep the command's own output readable: only warnings, on stderr.
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
    )
    sys.exit(main())
