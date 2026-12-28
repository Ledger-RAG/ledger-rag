"""Real annual reports that make a small benchmark index realistically large.

EDGAR-CORPUS (Apache-2.0) holds the sections of every 10-K. The filings carry no questions:
they are the haystack around another benchmark's evidence, because a search over a few
thousand passages says little about approximate or compressed search over many.

    python -m ledger_rag.evaluation.datasets.edgar_corpus --output data/edgar/distractors.jsonl
"""

import argparse
import gzip
import json
from collections.abc import Iterator
from datetime import date
from itertools import islice
from pathlib import Path

from ledger_rag.core.models import Document
from ledger_rag.evaluation.datasets.fetch import fetch_artifact
from ledger_rag.evaluation.datasets.sources import Artifact
from ledger_rag.evaluation.evidence import text_key
from ledger_rag.ingestion.chunking import chunk_document, contextual_text

REVISION = "7e90f0f342569b35213445f809cfaf3b91f9964f"


def _filings(split: str, sha256: str) -> Artifact:
    root = "https://huggingface.co/datasets/eloukas/edgar-corpus/resolve"
    name = f"edgar_corpus_2020_{split}.jsonl"
    return Artifact(name, f"{root}/{REVISION}/2020/{split}.jsonl", sha256)


# Together, every annual report of 2020 in the dataset. ``validate`` is a tenth of them.
FILINGS = {
    "validate": _filings(
        "validate", "89bba2f87645bf0e6639204987fe71434fcf6d63222cee7d92f85e192a2d9f59"
    ),
    "test": _filings("test", "5409efc829acfde7e1f96b93ff52be0b55e22dd47e2495986ce765f556538f72"),
    "train": _filings("train", "ee605e79b4ac9f91d6571228b3ad4c4db4509e741efba4438c679433a104f2bc"),
}
GROUP = "distractor"
# The narrative and financial sections; the rest is mostly exhibits and cross-references.
SECTIONS = {
    "section_1": "Business",
    "section_1A": "Risk factors",
    "section_7": "Management discussion and analysis",
    "section_7A": "Market risk",
    "section_8": "Financial statements",
}


def documents(filings: Path, tenant_id: str, shard: int = 0, shards: int = 1) -> Iterator[Document]:
    with filings.open() as lines:
        for line in islice(lines, shard, None, shards):
            filing = json.loads(line)
            for section, name in SECTIONS.items():
                if text := (filing.get(section) or "").strip():
                    yield Document(
                        id=f"edgar/{filing['filename']}/{section}",
                        tenant_id=tenant_id,
                        title=f"CIK {filing['cik']} annual report {filing['year']}, {name}",
                        text=text,
                        source="https://huggingface.co/datasets/eloukas/edgar-corpus",
                        published_at=date(int(filing["year"]), 12, 31),
                        allowed_groups=[GROUP],
                    )


def write_texts(filings: Path, output: Path, shard: int, shards: int) -> int:
    """Every ``shards``-th filing's passages as an index embeds them (benchmark chunking)."""
    rows = {}
    for document in documents(filings, "finqa", shard, shards):
        for chunk in chunk_document(document, profile="v1"):
            text = contextual_text(chunk)
            rows[text_key(text)] = text
    with gzip.open(output, "wt", compresslevel=4) as out:
        for key, text in rows.items():
            out.write(json.dumps({"key": key, "kind": "doc", "text": text}) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tenant", default="finqa")
    parser.add_argument("--parts", nargs="+", choices=list(FILINGS), default=["validate"])
    args = parser.parse_args()
    count = 0
    with args.output.open("w") as out:
        for part in args.parts:
            fetch_artifact(FILINGS[part], args.output.parent)
            for document in documents(args.output.parent / FILINGS[part].filename, args.tenant):
                out.write(document.model_dump_json() + "\n")
                count += 1
    print(json.dumps({"documents": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
