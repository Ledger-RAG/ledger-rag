"""Serve recorded vectors and reranker scores as ordinary model endpoints.

``compute/retrieval_lab.py`` computes them once on a GPU. Replaying them lets every index,
compression, fusion and depth experiment run the production retriever without a GPU, on
exactly the same model outputs.

    python -m ledger_rag.evaluation.replay --vectors gte.npz qwen.npz --scores bge.npz

* ``POST /v1/embeddings`` picks the files by the request's ``model`` (the Hugging Face id);
  several files of one model are served as one.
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

# What must be equal for two recordings to be one model's output.
SAME_MODEL = ("model", "revision", "runtime", "query_prompt", "document_prompt", "max_tokens")


class Recorded:
    """Rows of one or more ``.npz`` files of the same model, looked up by key."""

    def __init__(self, paths: Path | Sequence[Path], rows: str) -> None:
        parts: list[Any] = []
        metas: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}
        for path in [paths] if isinstance(paths, Path) else paths:
            with np.load(path) as stored:
                metas.append(json.loads(str(stored["meta"])))
                start = sum(len(part) for part in parts)
                parts.append(stored[rows])
                for i, key in enumerate(stored["keys"], start):
                    self._index.setdefault(str(key), i)
        self.meta: dict[str, Any] = metas[0]
        for other in metas[1:]:
            if any(other.get(name) != self.meta.get(name) for name in SAME_MODEL):
                raise ValueError("These recordings are not of the same model and settings")
        self.rows = parts[0] if len(parts) == 1 else np.concatenate(parts)

    def take(self, keys: Sequence[str]) -> Any:
        try:
            return self.rows[[self._index[key] for key in keys]]
        except KeyError:
            missing = sum(key not in self._index for key in keys)
            raise HTTPException(422, f"{missing} of {len(keys)} inputs were not recorded") from None


def shorten(rows: Any, dimensions: int | None) -> Any:
    """Matryoshka vectors cut to their first ``dimensions`` and scaled back to unit length."""
    if dimensions is None or dimensions == rows.shape[-1]:
        return rows
    if not 0 < dimensions < rows.shape[-1]:
        raise HTTPException(400, f"dimensions must be at most {rows.shape[-1]}")
    rows = rows[..., :dimensions].astype(np.float32)
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def neighbour_recall(
    recorded: Recorded,
    passages: Sequence[str],
    found: Mapping[str, Sequence[str]],
    k: int = 10,
    dimensions: int | None = None,
) -> float:
    """Share of each question's ``k`` exact nearest passages that a search returned.

    ``passages`` are the keys of everything indexed and ``found`` maps a question's key to the
    keys its search returned. Equal scores are interchangeable (boilerplate repeats verbatim).
    Exact scores are computed in blocks, so a corpus may be larger than memory allows twice.
    """
    questions = shorten(recorded.take(list(found)), dimensions).astype(np.float32).T
    best = np.full((k, len(found)), -np.inf, dtype=np.float32)
    for start in range(0, len(passages), 50_000):
        block = shorten(recorded.take(passages[start : start + 50_000]), dimensions)
        scores = np.vstack([best, block.astype(np.float32) @ questions])
        best = np.partition(scores, -k, axis=0)[-k:]
    total = 0.0
    for column, returned in enumerate(found.values()):
        if returned:
            hits = shorten(recorded.take(list(returned)[:k]), dimensions).astype(np.float32)
            near = hits @ questions[:, column] >= best[:, column].min() - 1e-5
            total += min(k, int(near.sum())) / k
    return total / len(found)


class EmbeddingRequest(BaseModel):
    model: str
    input: list[str]
    dimensions: int | None = None


class RerankRequest(BaseModel):
    query: str
    texts: list[str]


def create_replay(vectors: Sequence[Path], scores: Sequence[Path] = ()) -> FastAPI:
    files: dict[str, list[Path]] = {}
    for path in vectors:
        with np.load(path) as stored:
            files.setdefault(json.loads(str(stored["meta"]))["model"], []).append(path)
    encoders = {model: Recorded(paths, "vectors") for model, paths in files.items()}
    rerankers = {path.stem: Recorded(path, "scores") for path in scores}
    app = FastAPI(docs_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "embedders": [encoder.meta for encoder in encoders.values()]}

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict[str, Any]:
        if request.model not in encoders:
            raise HTTPException(404, "No vectors are recorded for this model")
        rows = encoders[request.model].take([text_key(text) for text in request.input])
        rows = shorten(rows, request.dimensions)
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
