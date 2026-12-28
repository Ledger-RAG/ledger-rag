"""``ledger init``: write an env file for a single local user."""

import argparse
import asyncio
import getpass
import os
import secrets
import sys
from pathlib import Path

import httpx

from ledger_rag.core.config import Settings, validate_service_url
from ledger_rag.generation.providers import _endpoint
from ledger_rag.retrieval.qdrant import same_model

# Never taken from flags: arguments are visible to every process on the machine.
KEY_NAMES = ("LEDGER_LLM_API_KEY", "LEDGER_EMBEDDING_API_KEY", "LEDGER_QDRANT_API_KEY")


def _answer(value: str | None, flag: str, question: str, default: str = "") -> str:
    if value:
        return value
    if sys.stdin.isatty():
        hint = f" [{default}]" if default else ""
        value = input(f"{question}{hint}: ").strip()
    if value or default:
        return value or default
    raise ValueError(f"{flag} is required")


def _keys() -> dict[str, str]:
    keys = {}
    for name in KEY_NAMES:
        value = os.environ.get(name, "")
        if not value and sys.stdin.isatty():
            value = getpass.getpass(f"{name} (empty for none): ").strip()
        if value:
            keys[name] = value
    return keys


async def probe_dimensions(base_url: str, model: str, key: str) -> int:
    """The embedding size, asked without ``dimensions`` so that any server answers."""
    validate_service_url(base_url)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            response = await client.post(
                _endpoint(base_url, "embeddings"),
                headers=headers,
                json={"model": model, "input": ["ledger"]},
            )
        response.raise_for_status()
        body = response.json()
        served = body.get("model")
        size = len(body["data"][0]["embedding"])
    except httpx.HTTPStatusError as exc:
        raise ValueError(
            f"The embedding server returned HTTP {exc.response.status_code}; check "
            "--embedding-base-url (it usually ends in /v1), --embedding-model and the key"
        ) from None
    except httpx.HTTPError:
        raise ValueError(
            "The embedding server is unreachable; start it, or pass --embedding-dimensions"
        ) from None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ValueError(
            "The embedding server did not answer like an OpenAI-compatible /embeddings"
        ) from None
    if isinstance(served, str) and served and not same_model(served, model):
        raise ValueError(
            f"The server reports model {served[:200]!r} for {model!r}. Pass "
            f"--embedding-model {served[:200]}, or set LEDGER_EMBEDDING_SPACE_ID to declare "
            "the vector space yourself and pass --embedding-dimensions"
        )
    return size


def _line(name: str, value: str) -> str:
    """Single-quoted values are literal for both python-dotenv and Docker Compose."""
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must not contain line breaks")
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"{name}='{escaped}'\n"


def _write(path: Path, values: dict[str, str], *, force: bool) -> None:
    content = "".join(_line(name, value) for name, value in values.items())
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL)
    with os.fdopen(os.open(path, flags, 0o600), "w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(content)


def run(args: argparse.Namespace) -> int:
    path: Path = args.env_file
    if path.exists() and not args.force:
        raise ValueError(f"{path} already exists; pass --force to overwrite it")
    llm_url = _answer(args.llm_base_url, "--llm-base-url", "OpenAI-compatible LLM base URL")
    llm_model = _answer(args.llm_model, "--llm-model", "LLM model name")
    embedding_url = _answer(
        args.embedding_base_url, "--embedding-base-url", "Embedding base URL", llm_url
    )
    embedding_model = _answer(args.embedding_model, "--embedding-model", "Embedding model name")
    qdrant_url = _answer(args.qdrant_url, "--qdrant-url", "Qdrant URL", "http://localhost:6333")
    keys = _keys()
    dimensions = args.embedding_dimensions or asyncio.run(
        probe_dimensions(embedding_url, embedding_model, keys.get("LEDGER_EMBEDDING_API_KEY", ""))
    )
    values = {
        "LEDGER_ENVIRONMENT": "development",
        "LEDGER_AUTH_MODE": "demo",
        "LEDGER_DEMO_TOKEN": secrets.token_urlsafe(32),
        "LEDGER_PROVIDER": "openai",
        "LEDGER_LLM_BASE_URL": llm_url,
        "LEDGER_LLM_MODEL": llm_model,
        "LEDGER_EMBEDDING_BASE_URL": embedding_url,
        "LEDGER_EMBEDDING_MODEL": embedding_model,
        "LEDGER_EMBEDDING_DIMENSIONS": str(dimensions),
        "LEDGER_RETRIEVAL_BACKEND": "qdrant",
        "LEDGER_QDRANT_URL": qdrant_url,
        **keys,
    }
    # The same validation the engine applies at startup, before anything is written.
    Settings.model_validate({k.removeprefix("LEDGER_").lower(): v for k, v in values.items()})
    _write(path, values, force=args.force)
    print(f"Wrote {path} (mode 600): embedding dimensions {dimensions}.")
    if keys:
        print(f"It holds these keys: {', '.join(keys)}. Do not commit it.")
    print(
        "The single local user's access token is LEDGER_DEMO_TOKEN in that file.\n"
        "Next: ledger doctor, then ledger ingest <folder>."
    )
    return 0
