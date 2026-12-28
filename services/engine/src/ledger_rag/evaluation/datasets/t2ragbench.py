"""T2-RAGBench adapter (CC-BY-4.0): context-independent questions over financial pages.

Schema, from the dataset card at the pinned revision (``sources.py``): one JSON object per
question with ``id``, ``context_id``, ``question``, ``program_answer`` (the answer used for
evaluation), ``original_answer`` (the source dataset's wording), ``context`` (the page's text
with its Markdown table), ``company_name``, ``report_year`` and, for FinQA and ConvFinQA,
``page_number``. ``context_id`` names the gold page; a page is indexed once.

Scale conventions differ between rows (``533000000.0`` for "$533 million", ``1212.0`` for a
table cell in millions), which ``evaluation.figures`` reads from the original wording.
"""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from ledger_rag.core.models import Document


def document(row: Mapping[str, Any], tenant: str) -> Document:
    year = int(row["report_year"])
    page = f", page {row['page_number']}" if row.get("page_number") else ""
    return Document(
        id=str(row["context_id"]),
        tenant_id=tenant,
        title=f"{row['company_name']} {year} annual report{page}",
        text=str(row["context"]),
        source=f"https://huggingface.co/datasets/G4KMU/t2-ragbench#{row['context_id']}",
        published_at=date(year, 12, 31),  # The dataset gives the report year only.
        metadata={"company": str(row["company_name"]), "fiscal_year": str(year)},
    )


def rows(lines: Iterable[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in lines if line.strip()]
