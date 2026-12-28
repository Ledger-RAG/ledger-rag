import gzip
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ledger_rag.core.models import Document
from ledger_rag.evaluation.benchmarks.finqa import Case, Corpus, write_texts
from ledger_rag.evaluation.evidence import text_key
from ledger_rag.evaluation.replay import Recorded, create_replay, neighbour_recall


def _save(path: Path, model: str, keys: list[str], **rows: Any) -> Path:
    np.savez(path, meta=json.dumps({"model": model}), keys=np.array(keys), **rows)
    return path


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    keys = [text_key("alpha"), text_key("beta")]
    small = _save(tmp_path / "small.npz", "org/small", keys, vectors=np.eye(2, dtype=np.float32))
    large = _save(tmp_path / "large.npz", "org/large", keys, vectors=np.eye(2, 3)[::-1])
    pairs = [f"{text_key('question')} {key}" for key in keys]
    scores = _save(tmp_path / "judge.npz", "org/judge", pairs, scores=np.array([0.25, 0.75]))
    return TestClient(create_replay([small, large], [scores]))


def test_vectors_come_from_the_requested_model_in_input_order(client: TestClient) -> None:
    def vectors(model: str) -> list[list[float]]:
        reply = client.post("/v1/embeddings", json={"model": model, "input": ["beta", "alpha"]})
        assert reply.json()["model"] == model
        return [row["embedding"] for row in reply.json()["data"]]

    assert vectors("org/small") == [[0, 1], [1, 0]]
    assert vectors("org/large") == [[1, 0, 0], [0, 1, 0]]


def test_scores_are_looked_up_by_question_and_passage(client: TestClient) -> None:
    reply = client.post("/judge/rerank", json={"query": "question", "texts": ["beta", "alpha"]})
    assert reply.json() == [{"index": 0, "score": 0.75}, {"index": 1, "score": 0.25}]


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/v1/embeddings", {"model": "org/small", "input": ["alpha", "new"]}, 422),
        ("/v1/embeddings", {"model": "org/other", "input": ["alpha"]}, 404),
        ("/judge/rerank", {"query": "another question", "texts": ["alpha"]}, 422),
        ("/other/rerank", {"query": "question", "texts": ["alpha"]}, 404),
    ],
)
def test_anything_not_recorded_is_an_error(
    client: TestClient, path: str, body: dict[str, Any], status: int
) -> None:
    assert client.post(path, json=body).status_code == status


def test_exported_texts_are_what_the_index_embeds(tmp_path: Path) -> None:
    from ledger_rag.ingestion.chunking import chunk_document, contextual_text

    page = Document(
        id="A/2020/page_1.pdf",
        tenant_id="finqa",
        title="A 2020",
        text="Sales rose.",
        source="https://example.test/a",
        published_at=date(2020, 12, 31),
    )
    corpus = Corpus(documents={page.id: page}, units={page.id: {"text_0": "Sales rose."}})
    case = Case("q1", "Did sales rise?", page.id, "A", ["Sales rose."], 1.0, "")
    output = tmp_path / "texts.jsonl.gz"
    assert write_texts(corpus, [case], output) == {"texts": 2}
    with gzip.open(output, "rt") as lines:
        rows = {row.pop("key"): row for row in map(json.loads, lines)}
    passage = contextual_text(chunk_document(page)[0])
    assert rows == {
        text_key(passage): {"kind": "doc", "text": passage},
        text_key(case.question): {"kind": "query", "text": case.question},
    }


def test_neighbour_recall_counts_ties_as_found(tmp_path: Path) -> None:
    keys = ["q", "near", "copy", "far", "other"]
    rows = np.array([[1, 0], [0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0, 1]], dtype=np.float32)
    recorded = Recorded(_save(tmp_path / "m.npz", "org/m", keys, vectors=rows), "vectors")
    passages = keys[1:]
    assert neighbour_recall(recorded, passages, {"q": ["copy"]}, k=1) == 1.0
    assert neighbour_recall(recorded, passages, {"q": ["far"]}, k=1) == 0.0
    assert neighbour_recall(recorded, passages, {"q": ["near", "far"]}, k=2) == 0.5
    assert neighbour_recall(recorded, passages, {"q": []}, k=2) == 0.0


def test_recordings_of_one_model_are_served_as_one_but_never_of_two(tmp_path: Path) -> None:
    first = _save(tmp_path / "a.npz", "org/m", [text_key("alpha")], vectors=np.eye(2)[:1])
    second = _save(tmp_path / "b.npz", "org/m", [text_key("beta")], vectors=np.eye(2)[1:])
    client = TestClient(create_replay([first, second]))
    reply = client.post("/v1/embeddings", json={"model": "org/m", "input": ["beta", "alpha"]})
    assert [row["embedding"] for row in reply.json()["data"]] == [[0, 1], [1, 0]]
    other = _save(tmp_path / "c.npz", "org/other", [text_key("beta")], vectors=np.eye(2)[1:])
    with pytest.raises(ValueError, match="not of the same model"):
        Recorded([first, other], "vectors")


def test_shortened_vectors_are_cut_and_rescaled(tmp_path: Path) -> None:
    rows = np.array([[3.0, 4.0, 12.0]], dtype=np.float32) / 13
    client = TestClient(
        create_replay([_save(tmp_path / "a.npz", "org/m", [text_key("alpha")], vectors=rows)])
    )
    body = {"model": "org/m", "input": ["alpha"], "dimensions": 2}
    reply = client.post("/v1/embeddings", json=body).json()
    assert reply["data"][0]["embedding"] == pytest.approx([0.6, 0.8])
    assert client.post("/v1/embeddings", json=body | {"dimensions": 4}).status_code == 400
