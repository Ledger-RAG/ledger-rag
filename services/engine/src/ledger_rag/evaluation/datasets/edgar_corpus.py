"""Real annual reports that make a small benchmark index realistically large.

EDGAR-CORPUS (Apache-2.0) holds the sections of every 10-K. The filings carry no questions:
they are the haystack around another benchmark's evidence, because a search over a few
thousand passages says little about approximate or compressed search over many.

    python -m ledger_rag.evaluation.datasets.edgar_corpus --output data/edgar/distractors.jsonl
"""

import argparse
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from ledger_rag.core.models import Document
from ledger_rag.evaluation.datasets.fetch import fetch_artifact
from ledger_rag.evaluation.datasets.sources import Artifact

REVISION = "7e90f0f342569b35213445f809cfaf3b91f9964f"
FILINGS = Artifact(
    "edgar_corpus_2020_validate.jsonl",
    f"https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/{REVISION}/2020/validate.jsonl",
    "89bba2f87645bf0e6639204987fe71434fcf6d63222cee7d92f85e192a2d9f59",
)
GROUP = "distractor"
# The narrative and financial sections; the rest is mostly exhibits and cross-references.
SECTIONS = {
    "section_1": "Business",
    "section_1A": "Risk factors",
    "section_7": "Management discussion and analysis",
    "section_7A": "Market risk",
    "section_8": "Financial statements",
}


def documents(filings: Path, tenant_id: str) -> Iterator[Document]:
    with filings.open() as lines:
        for line in lines:
            filing = json.loads(line)
            for section, name in SECTIONS.items():
                if text := (filing.get(section) or "").strip():
                    yield Document(
                        id=f"edgar/{filing['filename']}/{section}",
                        tenant_id=tenant_id,
                        title=f"CIK {filing['cik']} annual report {filing['year']}, {name}",
                        text=text,
                        source=FILINGS.url,
                        published_at=date(int(filing["year"]), 12, 31),
                        allowed_groups=[GROUP],
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tenant", default="finqa")
    args = parser.parse_args()
    fetch_artifact(FILINGS, args.output.parent)
    count = 0
    with args.output.open("w") as out:
        for document in documents(args.output.parent / FILINGS.filename, args.tenant):
            out.write(document.model_dump_json() + "\n")
            count += 1
    print(json.dumps({"documents": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
