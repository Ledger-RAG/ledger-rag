"""Serve recorded vectors and reranker scores as ordinary model endpoints.

``compute/retrieval_lab.py`` computes them once on a GPU. Replaying them lets every index,
compression, fusion and depth experiment run the production retriever without a GPU, on
exactly the same model outputs.

    python -m ledger_rag.evaluation.replay --vectors gte.npz qwen.npz --scores bge.npz

* ``POST /v1/embeddings`` picks the file by the request's ``model`` (the Hugging Face id).
* ``POST /<file name>/rerank`` replays ``<file name>.npz`` (TEI's rerank contract).

A text that was not recorded is an error, never a made-up vector.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ledger_rag.evaluation.evidence import text_key


class Recorded:
    """One ``.npz`` file: rows looked up by key."""

    def __init__(self, path: Path, rows: str) -> None:
        with np.load(path) as stored:
            self.meta: dict[str, Any] = json.loads(str(stored["meta"]))
            self.rows = stored[rows]
            self._index = {str(key): i for i, key in enumerate(stored["keys"])}

    def take(self, keys: Sequence[str]) -> Any:
        try:
            return self.rows[[self._index[key] for key in keys]]
        except KeyError:
            missing = sum(key not in self._index for key in keys)
            raise HTTPException(422, f"{missing} of {len(keys)} inputs were not recorded") from None


def neighbour_recall(
    recorded: Recorded, passages: Sequence[str], found: Mapping[str, Sequence[str]], k: int = 10
) -> float:
    """Share of each question's ``k`` exact nearest passages that a search returned.

    ``passages`` are the keys of everything indexed and ``found`` maps a question's key to the
    keys its search returned. Equal scores are interchangeable (boilerplate repeats verbatim).
    """
    indexed = recorded.take(passages)
    total = 0.0
    for question, returned in found.items():
        vector = recorded.take([question])[0]
        nearest = np.partition(indexed @ vector, -k)[-k:]
        hits = recorded.take(list(returned)[:k]) @ vector if returned else np.zeros(0)
        total += min(k, int((hits >= nearest.min() - 1e-5).sum())) / k
    return total / len(found)


class EmbeddingRequest(BaseModel):
    model: str
    input: list[str]


class RerankRequest(BaseModel):
    query: str
    texts: list[str]


def create_replay(vectors: Sequence[Path], scores: Sequence[Path] = ()) -> FastAPI:
    encoders = {(found := Recorded(path, "vectors")).meta["model"]: found for path in vectors}
    rerankers = {path.stem: Recorded(path, "scores") for path in scores}
    app = FastAPI(docs_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict[str, Any]:
        if request.model not in encoders:
            raise HTTPException(404, "No vectors are recorded for this model")
        rows = encoders[request.model].take([text_key(text) for text in request.input])
        return {
            "model": request.model,
            "data": [{"index": i, "embedding": row.tolist()} for i, row in enumerate(rows)],
        }

    @app.post("/{name}/rerank")
    def rerank(name: str, request: RerankRequest) -> list[dict[str, float]]:
        if name not in rerankers:
            raise HTTPException(404, "No scores are recorded under this name")
        query = text_key(request.query)
        rows = rerankers[name].take([f"{query} {text_key(text)}" for text in request.texts])
        return [{"index": i, "score": float(score)} for i, score in enumerate(rows)]

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", nargs="*", type=Path, default=[])
    parser.add_argument("--scores", nargs="*", type=Path, default=[])
    parser.add_argument("--port", type=int, default=9100)
    args = parser.parse_args()
    app = create_replay(args.vectors, args.scores)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
