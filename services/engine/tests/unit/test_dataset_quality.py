import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ledger_rag.evaluation.datasets import financebench, quality, tatqa
from ledger_rag.evaluation.datasets.quality import (
    UNKNOWN_DATE,
    FilingSection,
    FilingTable,
    SecFiling,
    audit,
    cross_dataset_overlap,
    docfinqa_build,
    filing_documents,
    finqa_build,
    iter_jsonl,
    normalize_text,
    parse_numeric_answer,
)
from ledger_rag.evaluation.datasets.schema import (
    CorpusDocument,
    QAItem,
    Turn,
    Unit,
    write_jsonl,
)
from ledger_rag.ingestion.chunking import chunk_document

TODAY = date(2026, 11, 30)


def document(identifier: str = "acme/2019/page_1", **extra: Any) -> CorpusDocument:
    fields: dict[str, Any] = {
        "id": identifier,
        "tenant_id": "bench",
        "title": "ACME 10-K 2019",
        "text": "Revenue was 120 in 2019.",
        "source": "https://example.test/acme",
        "published_at": date(2020, 2, 1),
        "allowed_groups": ["company:ACME"],
        "dataset": "tatqa",
        "company": "ACME",
        "fiscal_year": 2019,
        "units": [
            Unit(unit_id=f"{identifier}#table", kind="table", text="| a |", rows=[["a"]]),
            Unit(unit_id=f"{identifier}#paragraph_1", kind="text", text="Revenue was 120."),
        ],
    }
    fields.update(extra)
    return CorpusDocument(**fields)


def item(identifier: str = "q1", **extra: Any) -> QAItem:
    fields: dict[str, Any] = {
        "id": identifier,
        "dataset": "tatqa",
        "split": "dev",
        "question": "What was revenue in 2019?",
        "answer": "120",
        "answer_type": "number",
        "gold_document_ids": ["acme/2019/page_1"],
        "gold_unit_ids": ["acme/2019/page_1#table"],
        "license": "CC-BY-4.0",
        "usage": "train_ok",
        "metadata": {"answer_from": "table"},
    }
    fields.update(extra)
    return QAItem(**fields)


def test_clean_dataset_passes_and_report_has_no_text() -> None:
    report = audit([document()], [item()], today=TODAY)
    assert report["passed"] is True
    assert report["failures"] == []
    assert report["splits"] == {"dev": 1}
    serialized = json.dumps(report)
    assert "Revenue was" not in serialized and "What was revenue" not in serialized


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("120", 120.0),
        ("$1,234.5", 1234.5),
        ("(12)", -12.0),
        ("12.5%", 12.5),
        ("−3", -3.0),
        ("1e3", 1000.0),
        ("about 12", None),
        ("12 and 13", None),
        ("", None),
        ("nan", None),
        ("-$5", -5.0),
        ("−$1,234", -1234.0),
        ("(−$5)", -5.0),
        ("$ (5)", -5.0),
    ],
)
def test_parse_numeric_answer(answer: str, expected: float | None) -> None:
    assert parse_numeric_answer(answer) == expected


def test_normalization_collapses_case_punctuation_and_thousands() -> None:
    assert normalize_text("What was  Revenue, in 2019?") == normalize_text(
        "what was revenue in 2019"
    )
    assert normalize_text("1,234") == normalize_text("1234")
    assert normalize_text("ＡＢＣ") == "abc"


def test_detects_identity_evidence_and_answer_defects() -> None:
    items = [
        item("dup"),
        item("dup", question="Another question entirely?"),
        item("missing_doc", gold_document_ids=["nowhere"], gold_unit_ids=[]),
        item("missing_unit", gold_unit_ids=["acme/2019/page_1#paragraph_9"]),
        item("bad_number", answer="twelve", question="q bad number?"),
        item("empty", answer=" ", question="q empty?"),
        item("bad_yes", answer="maybe", answer_type="yes_no", question="q yes?"),
        item("span", answer="a", answer_type="multi_span", answers=["a"], question="q span?"),
        item(
            "turns",
            turns=[Turn(role="assistant", content="x")],
            question="q turns?",
        ),
        item("no_units", gold_unit_ids=[], question="q units?"),
    ]
    report = audit([document(), document()], items, today=TODAY)
    checks = report["checks"]
    assert checks["duplicate_item_ids"]["count"] == 1
    assert checks["duplicate_document_ids"]["count"] == 1
    assert checks["missing_gold_documents"]["examples"] == ["missing_doc"]
    assert checks["missing_gold_units"]["examples"] == ["missing_unit"]
    assert checks["malformed_numeric_answers"]["examples"] == ["bad_number"]
    assert checks["empty_answers"]["examples"] == ["empty"]
    assert checks["malformed_yes_no_answers"]["examples"] == ["bad_yes"]
    assert checks["multi_span_shape"]["status"] == "warn"
    assert checks["malformed_turn_history"]["examples"] == ["turns"]
    assert "no_units" in checks["items_without_unit_evidence"]["examples"]
    assert report["passed"] is False
    assert {"duplicate_item_ids", "missing_gold_units", "empty_answers"} <= set(report["failures"])


def test_missing_tables_for_table_backed_items_and_table_datasets() -> None:
    text_only = document(
        units=[Unit(unit_id="acme/2019/page_1#paragraph_1", kind="text", text="x")]
    )
    report = audit([text_only], [item(gold_unit_ids=[])], today=TODAY)
    # Both the table dataset document and the table-backed question are flagged.
    assert report["checks"]["missing_tables"]["count"] == 2


def test_cross_split_exact_and_normalized_leakage() -> None:
    items = [
        item("dev_1", split="dev"),
        item("test_1", split="test"),  # exact duplicate of dev_1
        item("train_1", split="train", question="WHAT was revenue in 2019"),  # normalized
    ]
    report = audit([document()], items, today=TODAY)
    checks = report["checks"]
    assert checks["cross_split_exact_question"]["count"] == 1
    assert checks["cross_split_normalized_question"]["count"] == 1
    assert checks["cross_split_documents"]["examples"] == ["acme/2019/page_1"]
    assert report["passed"] is False


def test_question_text_reuse_over_other_evidence_is_informational() -> None:
    other = document("beta/2019/page_2", company="BETA")
    items = [
        item("dev_1", split="dev"),
        item(
            "train_1",
            split="train",
            gold_document_ids=["beta/2019/page_2"],
            gold_unit_ids=["beta/2019/page_2#table"],
        ),
    ]
    report = audit([document(), other], items, today=TODAY)
    assert report["checks"]["cross_split_question_text"]["status"] == "info"
    assert report["checks"]["cross_split_exact_question"]["count"] == 0
    assert report["passed"] is True


def test_same_content_under_two_ids_across_splits() -> None:
    copy = document("acme-copy/2019/page_1")
    items = [
        item("dev_1", split="dev"),
        item(
            "train_1",
            split="train",
            question="Different question?",
            gold_document_ids=["acme-copy/2019/page_1"],
            gold_unit_ids=["acme-copy/2019/page_1#table"],
        ),
    ]
    report = audit([document(), copy], items, today=TODAY)
    assert report["checks"]["cross_split_document_content"]["count"] == 1


def test_metadata_completeness_checks() -> None:
    documents = [
        document("a", published_at=UNKNOWN_DATE, allowed_groups=[], company=None),
        document("b", published_at=date(2027, 1, 1)),
        document("c", published_at=date(2018, 6, 1), fiscal_year=2019, tenant_id="other"),
    ]
    items = [
        item("x", gold_document_ids=["a", "c"], gold_unit_ids=[]),
        item("y", split="train", usage="eval_only", question="eval only?", gold_unit_ids=[]),
    ]
    checks = audit(documents, items, today=TODAY)["checks"]
    assert checks["unknown_publication_date"]["examples"] == ["a"]
    assert checks["future_publication_date"]["examples"] == ["b"]
    assert checks["publication_before_fiscal_year"]["examples"] == ["c"]
    assert checks["public_within_tenant"]["examples"] == ["a"]
    assert checks["missing_company"]["examples"] == ["a"]
    assert checks["cross_tenant_gold"]["examples"] == ["x"]
    assert checks["eval_only_in_train"]["examples"] == ["y"]


def test_cross_dataset_overlap_compares_content_not_ids() -> None:
    reference = [document("finqa/acme")]
    candidate = [document("convfinqa/acme"), document("convfinqa/other", text="Unrelated.")]
    reference_items = [item("r", split="train", gold_document_ids=["finqa/acme"])]
    candidate_items = [
        item("c1", gold_document_ids=["convfinqa/acme"]),
        item("c2", question="Other?", gold_document_ids=["convfinqa/other"]),
    ]
    report = cross_dataset_overlap(reference, reference_items, candidate, candidate_items)
    assert report["candidate_evidence_documents"] == 2
    assert report["shared_evidence_documents"] == 1
    assert report["shared_evidence_examples"] == ["convfinqa/acme"]
    assert report["shared_normalized_questions"] == 1


def finqa_example(identifier: str, question: str = "what was the growth?") -> dict[str, Any]:
    return {
        "id": identifier,
        "filename": "ACME/2019/page_7.pdf",
        "pre_text": ["revenue grew in fiscal 2019 ."],
        "post_text": ["margins were stable ."],
        "table": [["", "2019", "2018"], ["revenue", "$ 120", "$ 100"]],
        "qa": {
            "question": question,
            "answer": "20%",
            "exe_ans": 0.2,
            "program": "subtract(120, 100), divide(#0, 100)",
            "gold_inds": {"table_1": "x", "text_99": "gone"},
        },
    }


def test_finqa_connector_maps_pages_and_keeps_stated_precision() -> None:
    documents, items = finqa_build(
        {"train": [finqa_example("ACME/2019/page_7.pdf-1")], "dev": [finqa_example("d-1")]}
    )
    assert [d.id for d in documents] == ["ACME/2019/page_7.pdf"]
    assert documents[0].dataset == "finqa"
    assert documents[0].allowed_groups == ["company:ACME"]
    dev = items[1]
    assert dev.id == "finqa/dev/d-1" and dev.answer == "0.2" and dev.answer_type == "number"
    assert dev.gold_unit_ids == ["ACME/2019/page_7.pdf#table_1"]
    assert dev.metadata["answer_text"] == "20%"
    assert dev.metadata["unknown_gold_units"] == 1
    assert dev.license == "MIT"
    # The dropped unknown gold key is still reported by the audit.
    assert (
        "finqa/dev/d-1"
        in audit(documents, items, today=TODAY)["checks"]["missing_gold_units"]["examples"]
    )
    report = audit(documents, items, today=TODAY)
    # Same question on the same page in train and dev is exact cross-split leakage.
    assert report["checks"]["cross_split_exact_question"]["count"] == 1


def test_real_adapters_round_trip_through_audit() -> None:
    context = {
        "table": {"uid": "t1", "table": [["", "2019"], ["Revenue", "120"]]},
        "paragraphs": [{"uid": "p", "order": 1, "text": "Revenue rose."}],
        "questions": [
            {
                "uid": "u1",
                "order": 1,
                "question": "What was revenue?",
                "answer": 120,
                "answer_type": "arithmetic",
                "answer_from": "table",
                "rel_paragraphs": [],
                "req_comparison": False,
                "scale": "",
                "derivation": "120",
            }
        ],
    }
    documents, items = tatqa.build({"dev": [context]})
    tatqa_report = audit(documents, items, today=TODAY)
    assert tatqa_report["passed"] is True

    row = {
        "financebench_id": "fb1",
        "company": "ACME",
        "doc_name": "ACME_2019_10K",
        "doc_type": "10k",
        "doc_period": 2019,
        "doc_link": "https://example.test/acme.pdf",
        "question": "What was revenue?",
        "question_type": "metrics-generated",
        "answer": "$120",
        "evidence": [
            {
                "doc_name": "ACME_2019_10K",
                "evidence_page_num": 3,
                "evidence_text": "Revenue 120",
                "evidence_text_full_page": "Revenue was 120.",
            }
        ],
    }
    fb_documents, fb_items = financebench.build([row])
    fb_report = audit(fb_documents, fb_items, today=TODAY)
    assert fb_report["passed"] is True
    assert fb_report["checks"]["eval_only_in_train"]["count"] == 0


def filing(**extra: Any) -> SecFiling:
    fields: dict[str, Any] = {
        "filing_id": "0000320193-19-000119",
        "company": "ACME",
        "cik": "0000320193",
        "fiscal_year": 2019,
        "filed_at": date(2019, 10, 31),
        "source": "https://www.sec.gov/Archives/edgar/data/320193/x.htm",
        "sections": [
            FilingSection(section_id="item7", title="MD&A", text="Para one.\n\nPara two."),
            FilingSection(section_id="item8", title="Financial Statements", text="Notes."),
        ],
        "tables": [
            FilingTable(
                table_id="t1",
                section_id="item8",
                title="Income statement",
                rows=[["", "2019"], ["Revenue", "120"]],
            )
        ],
    }
    fields.update(extra)
    return SecFiling(**fields)


def test_sec_filing_maps_sections_tables_and_access_metadata() -> None:
    documents = filing_documents(filing(), tenant_id="sec")
    assert [d.id for d in documents] == [
        "sec_filing/0000320193-19-000119/item7/part_1",
        "sec_filing/0000320193-19-000119/item8/part_1",
    ]
    statements = documents[1]
    assert statements.published_at == date(2019, 10, 31)
    assert statements.allowed_groups == ["company:ACME"]
    assert statements.tenant_id == "sec"
    assert [unit.kind for unit in statements.units] == ["text", "table"]
    assert statements.units[1].unit_id == f"{statements.id}#table_t1"
    assert "| Revenue | 120 |" in statements.text
    # Documents are directly ingestible.
    assert chunk_document(statements.to_document())


def test_sec_filing_splits_long_sections_and_flags_unknown_dates() -> None:
    long_text = "\n\n".join("word " * 300 for _ in range(10))
    documents = filing_documents(
        filing(
            filed_at=None,
            sections=[FilingSection(section_id="item1", text=long_text)],
            tables=[],
        ),
        tenant_id="sec",
        max_part_chars=2000,
    )
    assert len(documents) > 1
    assert all(len(d.text) <= 2000 + 10 for d in documents)
    assert all(d.published_at == UNKNOWN_DATE for d in documents)
    report = audit(documents, [], today=TODAY)
    assert report["checks"]["unknown_publication_date"]["count"] == len(documents)


def test_sec_filing_validation() -> None:
    with pytest.raises(ValidationError, match="unknown sections"):
        filing(tables=[FilingTable(table_id="t", section_id="nope", rows=[["a"]])])
    with pytest.raises(ValidationError, match="at least one"):
        filing(sections=[], tables=[])
    with pytest.raises(ValueError, match="max_part_chars"):
        filing_documents(filing(), tenant_id="sec", max_part_chars=10)


def test_docfinqa_rows_deduplicate_filings_and_stream_from_jsonl(tmp_path: Path) -> None:
    context = "ACME 10-K.\n\nRevenue was 120 in 2019.\n\n" + "Detail. " * 400
    rows = [
        {"Context": context, "Question": "What was revenue?", "Answer": 120, "Program": "120"},
        {"context": context, "question": "Revenue in percent?", "answer": "12.5%"},
    ]
    path = tmp_path / "docfinqa_dev.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "\n")
    documents, items = docfinqa_build(
        iter_jsonl(path),
        split="dev",
        license="user-verified",
        usage="eval_only",
        source="https://example.test/docfinqa",
        max_part_chars=1000,
    )
    assert len(documents) > 1  # one filing, several bounded parts
    assert len({d.id.rsplit("/", 2)[0] for d in documents}) == 1
    assert items[0].answer == "120" and items[0].answer_type == "number"
    assert items[1].answer_type == "percent"
    assert items[0].gold_document_ids == [d.id for d in documents]
    assert items[0].metadata["gold_granularity"] == "filing"
    assert items[0].program == "120" and items[1].program is None
    report = audit(documents, items, today=TODAY)
    assert report["checks"]["unknown_publication_date"]["count"] == len(documents)
    assert report["checks"]["missing_gold_documents"]["count"] == 0


def test_docfinqa_rejects_rows_without_required_fields() -> None:
    with pytest.raises(ValueError, match="'answer'"):
        docfinqa_build(
            [{"Context": "x", "Question": "q"}],
            split="dev",
            license="l",
            usage="eval_only",
            source="s",
        )


def test_iter_jsonl_rejects_non_objects(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="line 1"):
        list(iter_jsonl(path))


def test_load_normalized_round_trip(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "documents.jsonl", [document()])
    write_jsonl(tmp_path / "questions.jsonl", [item()])
    documents, items = quality.load_normalized(tmp_path)
    assert documents[0].id == "acme/2019/page_1" and items[0].id == "q1"
