import argparse
import gzip
import json
from datetime import date
from pathlib import Path

import pytest

from ledger_rag.core.models import Chunk, Document, Hit, Principal
from ledger_rag.evaluation import figures
from ledger_rag.evaluation.benchmarks import pages, service
from ledger_rag.evaluation.evidence import text_key


def _hit(page: str) -> Hit:
    chunk = Chunk(
        id=f"{page}-0",
        document_id=page,
        tenant_id=service.TENANT,
        title=page,
        published_at=date(2024, 1, 1),
        source=f"test://{page}",
        text="text",
        parent_text="text",
        ordinal=0,
        content_hash="0",
    )
    return Hit(chunk=chunk, score=1.0)


def test_several_passages_of_one_page_take_one_place() -> None:
    metrics = pages.page_metrics([_hit("a"), _hit("a"), _hit("b"), _hit("gold")], ["gold"])
    assert metrics["page_mrr@3"] == pytest.approx(1 / 3)
    assert metrics["page_recall@1"] == 0 and metrics["page_recall@3"] == 1
    assert set(pages.page_metrics([_hit("a")], ["gold"]).values()) == {0.0}


def _parse(*argv: str) -> argparse.Namespace:
    parser = pages.build_parser()
    args = parser.parse_args(list(argv))
    pages.validate_args(parser, args)
    return args


def test_the_service_is_a_configuration_and_test_questions_stay_sealed() -> None:
    args = _parse("retrieval", "--dataset", "financebench", "--configs", "dense", "service")
    assert args.configs == ["dense", "service"]
    sealed = ("retrieval", "--dataset", "t2-ragbench-finqa", "--dataset-split", "test")
    with pytest.raises(SystemExit):
        _parse(*sealed)
    assert _parse(*sealed, "--unseal-test").dataset_split == "test"
    with pytest.raises(SystemExit):
        _parse("answers", "--dataset", "financebench")


def test_recorded_texts_are_exactly_what_ingestion_embeds(tmp_path: Path) -> None:
    page = Document(
        id="p1",
        tenant_id=service.TENANT,
        title="Quillon Foods 10-K 2023",
        text="Net sales were 4,820 million.",
        source="test://p1",
        published_at=date(2023, 12, 31),
    )
    workload = service.Workload(
        name="t",
        split="dev",
        sha256="0",
        cases=[
            service.Case(
                id="q",
                question="What were net sales?",
                gold=figures.Gold(value=4820),
                gold_documents=("p1",),
                cluster="p1",
            )
        ],
        documents=[page],
    )
    out = tmp_path / "texts.jsonl.gz"
    planned = ["Quillon net sales 2023", "What were net sales?"]
    assert pages.write_texts(workload, "v1", out, planned) == {"texts": 3}
    with gzip.open(out, "rt") as lines:
        rows = [json.loads(line) for line in lines]
    assert {row["kind"] for row in rows} == {"doc", "query"}
    assert all(row["key"] == text_key(row["text"]) for row in rows)


async def test_the_parts_the_planner_searches_for_are_recorded() -> None:
    def page(company: str) -> Document:
        return Document(
            id=company,
            tenant_id=service.TENANT,
            title=f"{company} 10-K 2023",
            text="Net sales were 4,820 million.",
            source=f"test://{company}",
            published_at=date(2023, 12, 31),
            metadata={"company": company},
        )

    question = "Compare net sales of Quillon Foods and Marrow Freight in 2023"
    workload = service.Workload(
        name="t",
        split="dev",
        sha256="0",
        cases=[
            service.Case(
                id="q",
                question=question,
                gold=figures.Gold(value=1),
                gold_documents=(),
                cluster="q",
            )
        ],
        documents=[page("Quillon Foods"), page("Marrow Freight")],
    )
    who = Principal(subject="b", tenant_id=service.TENANT, groups=[])
    asked = await pages.planned_questions(
        _parse("retrieval", "--dataset", "financebench"), workload, who
    )
    assert len(asked) >= 2
    assert any("Quillon" in q and "Marrow" not in q for q in asked)
