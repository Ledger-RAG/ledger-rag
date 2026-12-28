"""Batch embedding and reranking of public benchmark text on one Modal GPU per model.

Retrieval experiments need vectors and pair scores, not a running service: each job reads
texts from the ``ledger-lab`` volume, writes arrays back and stops. The arrays are then
replayed through the production retriever without a GPU (``evaluation/replay.py``), so one
embedding pass serves every index, compression and fusion setting.

    ledgerctl modal -- run compute/retrieval_lab.py --job embed --name finqa_v1 \\
        --models gte-modernbert,qwen3-embedding-0.6b

Containers get no secrets and no access to other volumes, because some models run code
from their pinned Hugging Face commit.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import modal

LAB = Path("/lab")
MAX_TOKENS = 1024
# Public models pinned to commits. ``custom_code`` runs code from that commit; ``query_prompt``
# names the prompt a model card asks for when the checkpoint does not apply it by default.
EMBEDDERS: dict[str, dict[str, Any]] = {
    "gte-modernbert": {
        "id": "Alibaba-NLP/gte-modernbert-base",
        "revision": "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
    },
    "qwen3-embedding-0.6b": {
        "id": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    },
    "harrier-0.6b": {
        "id": "microsoft/harrier-oss-v1-0.6b",
        "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "query_prompt": "web_search_query",
    },
    "pplx-embed-0.6b": {
        "id": "perplexity-ai/pplx-embed-v1-0.6b",
        "revision": "2c4d510dd4a732063c31a0f70193e35067b51fd8",
        "custom_code": True,
    },
    "embeddinggemma-2": {
        "id": "google/embeddinggemma-2",
        "revision": "f9972ac22e696a105c482202646979e33e4b5a1e",
    },
    "nemotron-embed-1b": {
        "id": "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "revision": "ab4d88adee8bd90a9435da5cc3c44088d9e9faa1",
    },
}
RERANKERS: dict[str, dict[str, Any]] = {
    "gte-reranker": {
        "id": "Alibaba-NLP/gte-reranker-modernbert-base",
        "revision": "f7481e6055501a30fb19d090657df9ec1f79ab2c",
    },
    "bge-reranker-v2-m3": {
        "id": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    },
    "qwen3-reranker-0.6b": {
        "id": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "yes_no": True,
    },
    "qwen3-reranker-4b": {
        "id": "Qwen/Qwen3-Reranker-4B",
        "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
        "yes_no": True,
    },
    "nemotron-rerank-1b": {
        "id": "nvidia/Nemotron-3.5-Rerank-1B-BF16",
        "revision": "d92998e5f2759b9668c592dc1a7bd41fc8448ef6",
        "custom_code": True,
    },
}
INSTRUCTION = (
    "Given a question about a company's financial report, retrieve the passages that answer it"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.15.0",
        "sentence-transformers==6.3.0",
        "transformers==5.27.1",
        "accelerate",
        # Text-only use of multimodal checkpoints still loads their image processors.
        "torchvision",
        "pillow",
    )
    .env({"HF_HOME": "/cache", "TOKENIZERS_PARALLELISM": "true"})
)
app = modal.App("ledger-retrieval-lab", image=image)
lab = modal.Volume.from_name("ledger-lab", create_if_missing=True)
cache = modal.Volume.from_name("ledger-lab-cache", create_if_missing=True)
JOB: dict[str, Any] = {
    "volumes": {str(LAB): lab, "/cache": cache},
    "timeout": 40 * 60,
    "max_containers": 6,
    "retries": 0,
}


def _rows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as lines:
        return [json.loads(line) for line in lines]


def _save(path: Path, meta: dict[str, Any], **arrays: Any) -> dict[str, Any]:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=json.dumps(meta), **arrays)
    lab.commit()
    cache.commit()
    return meta


@app.function(**JOB)
def embed(name: str, model: str, half: bool = False) -> dict[str, Any]:
    """Unit vectors for ``texts/<name>.jsonl.gz`` rows ``{"key", "kind", "text"}``.

    ``half`` stores 16-bit floats, which is what makes a million 2048-value vectors portable.
    """
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    spec = EMBEDDERS[model]
    rows = _rows(LAB / "texts" / f"{name}.jsonl.gz")
    loaded = time.perf_counter()
    encoder = SentenceTransformer(
        spec["id"],
        revision=spec["revision"],
        trust_remote_code=bool(spec.get("custom_code")),
        model_kwargs={"dtype": torch.bfloat16},
    )
    encoder.max_seq_length = min(encoder.max_seq_length or MAX_TOKENS, MAX_TOKENS)
    started = time.perf_counter()
    vectors: Any = None
    asked = {"prompt_name": spec["query_prompt"]} if "query_prompt" in spec else {}
    for kind, encode, options in (
        ("doc", encoder.encode_document, {}),
        ("query", encoder.encode_query, asked),
    ):
        index = [i for i, row in enumerate(rows) if row["kind"] == kind]
        if not index:
            continue
        found = encode(
            [rows[i]["text"] for i in index],
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
            **options,
        )
        if vectors is None:
            kind_of = np.float16 if half else np.float32
            vectors = np.zeros((len(rows), found.shape[1]), dtype=kind_of)
        vectors[index] = found
    seconds = time.perf_counter() - started
    lengths = np.sqrt(np.einsum("ij,ij->i", vectors, vectors, dtype=np.float32))
    if not half:
        vectors /= lengths[:, None]
    if not np.isfinite(vectors).all() or np.abs(lengths - 1).max() > 0.02:
        raise RuntimeError(f"{model} produced a zero or non-finite vector")
    meta = {
        "name": name,
        "model": spec["id"],
        "revision": spec["revision"],
        "runtime": "sentence-transformers-6.3.0-bfloat16",
        "query_prompt": encoder.prompts.get(spec.get("query_prompt", "query"), ""),
        "document_prompt": encoder.prompts.get("document", ""),
        "max_tokens": encoder.max_seq_length,
        "dimensions": int(vectors.shape[1]),
        "stored_as": str(vectors.dtype),
        "texts": len(rows),
        "load_seconds": round(started - loaded, 1),
        "encode_seconds": round(seconds, 1),
        "gpu": torch.cuda.get_device_name(0),
    }
    keys = np.array([row["key"] for row in rows])
    return _save(LAB / "vectors" / name / f"{model}.npz", meta, keys=keys, vectors=vectors)


def _yes_no_scores(spec: dict[str, Any], pairs: list[tuple[str, str]]) -> list[float]:
    """Qwen3-Reranker as its model card runs it: P(yes) of the last token."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec["id"], revision=spec["revision"], padding_side="left"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["id"], revision=spec["revision"], dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    prefix = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    head = tokenizer.encode(prefix, add_special_tokens=False)
    tail = tokenizer.encode(suffix, add_special_tokens=False)
    yes, no = (tokenizer.convert_tokens_to_ids(word) for word in ("yes", "no"))
    texts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
    encoded = tokenizer(texts, truncation=True, max_length=MAX_TOKENS, add_special_tokens=False)
    ids = [head + row + tail for row in encoded["input_ids"]]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    scores = [0.0] * len(ids)
    for start in range(0, len(order), 64):
        batch = order[start : start + 64]
        padded = tokenizer.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**padded.to("cuda"), logits_to_keep=1).logits[:, -1]
        chances = torch.log_softmax(logits[:, [no, yes]].float(), dim=1)[:, 1].exp()
        for i, score in zip(batch, chances.tolist(), strict=True):
            scores[i] = score
    return scores


def _cross_encoder_scores(spec: dict[str, Any], pairs: list[tuple[str, str]]) -> list[float]:
    import torch
    from sentence_transformers import CrossEncoder

    encoder = CrossEncoder(
        spec["id"],
        revision=spec["revision"],
        trust_remote_code=bool(spec.get("custom_code")),
        max_length=MAX_TOKENS,
        model_kwargs={"dtype": torch.bfloat16},
    )
    return [float(x) for x in encoder.predict(pairs, batch_size=128, convert_to_numpy=True)]


@app.function(**JOB)
def rerank(name: str, model: str) -> dict[str, Any]:
    """Scores for ``pairs/<name>.json.gz``: ``{"texts": {key: text}, "pairs": [[q, d], ...]}``."""
    import numpy as np
    import torch

    spec = RERANKERS[model]
    with gzip.open(LAB / "pairs" / f"{name}.json.gz", "rt") as source:
        job = json.load(source)
    texts, pairs = job["texts"], job["pairs"]
    started = time.perf_counter()
    score = _yes_no_scores if spec.get("yes_no") else _cross_encoder_scores
    scores = np.array(score(spec, [(texts[q], texts[d]) for q, d in pairs]), dtype=np.float32)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"{model} produced a non-finite score")
    meta = {
        "name": name,
        "model": spec["id"],
        "revision": spec["revision"],
        "pairs": len(pairs),
        "max_tokens": MAX_TOKENS,
        "seconds_with_load": round(time.perf_counter() - started, 1),
        "gpu": torch.cuda.get_device_name(0),
    }
    keys = np.array([f"{q} {d}" for q, d in pairs])
    return _save(LAB / "scores" / name / f"{model}.npz", meta, keys=keys, scores=scores)


@app.local_entrypoint()
def main(job: str, name: str, models: str, gpu: str = "L4", half: bool = False) -> None:
    if job not in {"embed", "rerank"} or (half and job != "embed"):
        raise SystemExit("--job must be embed or rerank, and --half is for embed")
    registry = EMBEDDERS if job == "embed" else RERANKERS
    chosen = [model.strip() for model in models.split(",") if model.strip()]
    unknown = sorted(set(chosen) - set(registry))
    if unknown or not chosen:
        raise SystemExit(f"unknown models {unknown}; choose from {sorted(registry)}")
    sized: Any = (embed if job == "embed" else rerank).with_options(gpu=gpu)
    options = {"half": True} if half else {}
    failed = []
    calls = {
        f"{texts}/{model}": sized.spawn(texts, model, **options)
        for texts in name.split(",")
        for model in chosen
    }
    for arm, call in calls.items():
        try:
            print(json.dumps(call.get()))
        except Exception as exc:  # one arm must not hide the others' results
            failed.append(arm)
            print(json.dumps({"arm": arm, "failed": type(exc).__name__, "why": str(exc)[:300]}))
    if failed:
        raise SystemExit(f"failed: {failed}")
