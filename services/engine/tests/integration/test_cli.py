"""The ``ledger`` command end to end: a fake OpenAI-compatible server on loopback and an
in-memory Qdrant stand in for the user's model server and index. All filings are invented."""

import hashlib
import json
import os
import re
import stat
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from dotenv import dotenv_values
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from ledger_rag.cli import main
from ledger_rag.core.models import Principal
from ledger_rag.retrieval import qdrant

DIMENSIONS = 64
FILINGS = {
    "northwind/2024.md": (
        "# Northwind Robotics annual report 2024\n\n"
        "Northwind Robotics revenue was USD 412 million in fiscal 2024.\n"
    ),
    "harbor/2024.txt": "Harbor Foods revenue was USD 958 million in fiscal 2024.\n",
    "lumen.html": (
        "<html><body><h1>Lumen Grid annual report</h1>"
        "<p>Lumen Grid operating income was USD 77 million in fiscal 2024.</p></body></html>"
    ),
}


@dataclass
class Server:
    url: str = ""
    model_suffix: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)


def _vector(text: str) -> list[float]:
    vector = [0.01] * DIMENSIONS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[hashlib.sha256(word.encode()).digest()[0] % DIMENSIONS] += 1.0
    return vector


def _completion(body: dict[str, Any]) -> str:
    """Quote the retrieved sentence about the question's subject, with its citation."""
    try:
        payload = json.loads(body["messages"][-1]["content"])
    except ValueError:
        return "OK"
    for item in payload.get("evidence", []):
        match = re.search(r"Northwind Robotics revenue was USD 412 million", item["text"])
        if match:
            return f"{match.group(0)} in fiscal 2024 [{item['id']}]."
    return "NO_ANSWER"


@pytest.fixture
def server() -> Iterator[Server]:
    state = Server()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append({"path": self.path, "body": body})
            if self.path == "/v1/embeddings":
                if "dimensions" in body:  # like vLLM with a fixed-size model
                    return self._send(400, {"error": "dimensions is not supported"})
                reply: dict[str, Any] = {
                    "model": body["model"] + state.model_suffix,
                    "data": [
                        {"index": i, "embedding": _vector(text)}
                        for i, text in enumerate(body["input"])
                    ],
                }
            else:
                message = {"role": "assistant", "content": _completion(body)}
                reply = {
                    "model": body["model"],
                    "choices": [{"message": message, "finish_reason": "stop"}],
                }
            self._send(200, reply)

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{http.server_address[1]}/v1"
    yield state
    http.shutdown()
    http.server_close()


class SharedIndex:
    """One in-memory Qdrant that outlives the command that opened it."""

    def __init__(self) -> None:
        self.client = AsyncQdrantClient(":memory:")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    async def get_collection(self, name: str) -> Any:
        # A server answers 404 for a missing collection; local mode raises ValueError.
        if not await self.client.collection_exists(name):
            raise UnexpectedResponse(404, "Not Found", b"", httpx.Headers())
        return await self.client.get_collection(name)

    async def close(self) -> None:
        pass


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in [n for n in os.environ if n.startswith("LEDGER_")]:
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    index = SharedIndex()
    monkeypatch.setattr(qdrant, "AsyncQdrantClient", lambda **kwargs: index)
    for name, text in FILINGS.items():
        path = tmp_path / "docs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def init(server: Server, *extra: str) -> int:
    return main(
        [
            "init",
            "--llm-base-url",
            server.url,
            "--llm-model",
            "local-llm",
            "--embedding-base-url",
            server.url,
            "--embedding-model",
            "local-embed",
            *extra,
        ]
    )


def embedded(server: Server) -> int:
    return sum(len(r["body"]["input"]) for r in server.requests if r["path"] == "/v1/embeddings")


def test_init_ingest_ask_answers_with_a_citation(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert init(server) == 0
    env = dotenv_values(".env")
    assert env["LEDGER_EMBEDDING_DIMENSIONS"] == str(DIMENSIONS)
    assert stat.S_IMODE(Path(".env").stat().st_mode) == 0o600
    token = env["LEDGER_DEMO_TOKEN"]
    assert token and token not in capsys.readouterr().out

    assert main(["doctor"]) == 0
    assert "does not exist yet" in capsys.readouterr().out

    assert main(["ingest", "docs", "--published", "2025-02-01"]) == 0
    out = capsys.readouterr().out
    assert "3 added" in out and "added    northwind/2024.md: published 2025-02-01" in out

    assert main(["ask", "What was Northwind Robotics revenue in fiscal 2024?"]) == 0
    out = capsys.readouterr().out
    assert "USD 412 million in fiscal 2024 [C" in out
    assert "*[C" in out and "northwind/2024.md, published 2025-02-01" in out

    assert main(["ask", "What was Northwind Robotics revenue?", "--as-of", "2024-01-01"]) == 0
    assert "none retrieved" in capsys.readouterr().out

    assert main(["doctor"]) == 0
    assert "identity matches" in capsys.readouterr().out
    assert all("dimensions" not in r["body"] for r in server.requests)


def test_reruns_skip_unchanged_files_and_keep_stored_values(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert init(server) == 0
    first = ["ingest", "docs", "--published", "2025-02-01", "--group", "analyst"]
    assert main([*first, "--company", "Northwind Robotics"]) == 0
    capsys.readouterr()
    before = embedded(server)

    # Nothing is said about date, ACL or company: the stored ones stand.
    assert main(["ingest", "docs"]) == 0
    assert "3 unchanged" in capsys.readouterr().out
    assert embedded(server) == before

    changed = home / "docs" / "harbor" / "2024.txt"
    changed.write_text("Harbor Foods revenue was USD 960 million in fiscal 2024.\n")
    os.utime(changed, (0, datetime(2025, 6, 7, tzinfo=UTC).timestamp()))
    assert main(["ingest", "docs"]) == 0
    out = capsys.readouterr().out
    # Changed content does not inherit the old publication date, and the output says so.
    assert "updated  harbor/2024.txt: published 2025-06-07 from the file's modification" in out
    assert "1 updated, 2 unchanged" in out

    assert main(["ingest", "docs", "--group", "finance"]) == 0
    out = capsys.readouterr().out
    assert "3 access updated" in out and "cannot read" in out


def test_manifest_sets_values_per_file_and_failures_are_reported_per_file(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert init(server) == 0
    (home / "docs" / "broken.pdf").write_bytes(b"%PDF-1.4 not a real document")
    (home / "docs" / "empty.md").write_text("")
    (home / "docs" / "photo.png").write_bytes(b"png")
    manifest = home / "docs" / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "file": "lumen.html",
                "published_at": "2024-03-04",
                "title": "Lumen Grid 10-K",
                "company": "Lumen Grid",
            }
        )
        + "\n"
        + json.dumps({"file": "missing.md", "published_at": "2024-01-01"})
        + "\n"
    )

    assert main(["ingest", "docs", "--manifest", str(manifest)]) == 1

    out = capsys.readouterr().out
    assert "added    lumen.html: published 2024-03-04\n" in out
    assert "FAILED   broken.pdf:" in out
    assert "FAILED   empty.md: Document is empty" in out
    assert "FAILED   missing.md: in the manifest but not found" in out
    assert "skipped  photo.png" in out and "skipped  manifest.jsonl" not in out
    assert "3 added, 1 skipped, 3 failed" in out


async def test_company_names_are_recognized_only_for_those_who_may_read_them(
    server: Server, home: Path
) -> None:
    import asyncio

    assert await asyncio.to_thread(init, server) == 0
    base = ["ingest", "docs/lumen.html", "--published", "2025-01-01", "--company"]
    assert await asyncio.to_thread(main, [*base, "Lumen Grid"]) == 0
    other = ["ingest", "docs/northwind", "--published", "2025-01-01", "--tenant", "other"]
    assert await asyncio.to_thread(main, [*other, "--company", "Secret Acquirer"]) == 0
    secret = ["ingest", "docs/harbor", "--published", "2025-01-01", "--group", "board"]
    assert await asyncio.to_thread(main, [*secret, "--company", "Harbor Foods"]) == 0

    from ledger_rag.cli import load_settings
    from ledger_rag.planning.planner import make_planner

    settings = load_settings(Path(".env"))
    store = qdrant.QdrantRetriever(settings)
    planner = make_planner(settings, None, store)
    analyst = Principal(subject="a", tenant_id="demo", groups=["analyst"])
    gazetteer = await planner.corpus_gazetteer(analyst)
    question = "Compare Lumen Grid, Harbor Foods and Secret Acquirer revenue."
    assert gazetteer.companies(question) == ["Lumen Grid"]
    board = analyst.model_copy(update={"groups": ["board"]})
    assert set((await planner.corpus_gazetteer(board)).companies(question)) == {
        "Lumen Grid",
        "Harbor Foods",
    }
    await planner.close()


def test_init_never_overwrites_without_force(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Path(".env").write_text("KEEP=1\n")
    assert init(server) == 1
    assert Path(".env").read_text() == "KEEP=1\n"
    assert "--force" in capsys.readouterr().err
    assert init(server, "--force") == 0
    assert "KEEP" not in Path(".env").read_text()


def test_init_stores_keys_from_the_environment_without_printing_them(
    server: Server,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = "not-a-real-key-'quoted' $HOME #x"
    monkeypatch.setenv("LEDGER_LLM_API_KEY", key)
    assert init(server) == 0
    captured = capsys.readouterr()
    assert key not in captured.out + captured.err
    assert dotenv_values(".env", interpolate=False)["LEDGER_LLM_API_KEY"] == key


def test_init_names_the_served_model_when_it_differs(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.model_suffix = ":latest"
    assert init(server) == 1
    assert "--embedding-model local-embed:latest" in capsys.readouterr().err
    assert not Path(".env").exists()


def test_doctor_fails_and_names_the_setting(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert init(server) == 0
    env = Path(".env").read_text().replace(server.url, "http://127.0.0.1:1/v1")
    Path(".env").write_text(env + "LEDGER_UPSTREAM_MAX_RETRIES='0'\n")
    capsys.readouterr()

    assert main(["doctor"]) == 1

    out = capsys.readouterr().out
    assert re.search(r"FAIL +llm .*LEDGER_LLM_BASE_URL", out)
    assert re.search(r"FAIL +embeddings .*LEDGER_EMBEDDING_BASE_URL", out)


def test_ask_refuses_outside_single_user_mode(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Path(".env").write_text(
        "LEDGER_AUTH_MODE=oidc\nLEDGER_OIDC_ISSUER=https://id.example\n"
        "LEDGER_OIDC_AUDIENCE=ledger\nLEDGER_OIDC_JWKS_URL=https://id.example/jwks\n"
    )
    assert main(["ask", "anything"]) == 1
    assert "single-user mode" in capsys.readouterr().err
    assert main(["ingest", "docs"]) == 1


def test_ingest_applies_the_pii_policy(
    server: Server, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert init(server) == 0
    with Path(".env").open("a") as stream:
        stream.write("LEDGER_PII_MODE='block'\n")
    (home / "docs" / "contact.txt").write_text("Write to jane.doe@corp-mail.test about it.\n")

    assert main(["ingest", "docs/contact.txt"]) == 1

    assert "FAILED   contact.txt: blocked by the PII policy" in capsys.readouterr().out
    assert all("jane.doe" not in json.dumps(r["body"]) for r in server.requests)
