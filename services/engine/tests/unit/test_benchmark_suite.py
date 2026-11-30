import json
import math
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from ledger_rag.evaluation.benchmarks.golden import (
    ARMS,
    _vote,
    load_golden,
    run_golden,
    table_rows,
)
from ledger_rag.evaluation.benchmarks.suite import (
    BenchmarkItem,
    BenchmarkPrediction,
    BenchmarkQuery,
    abstention_metrics,
    answer_correct,
    build_report,
    calibration_metrics,
    citation_metrics,
    compare_arms,
    evaluate_arm,
    from_docfinqa,
    from_finqa,
    from_qa_item,
    from_tatqa,
    numeric_match,
    parse_quantity,
    render_json,
    render_markdown,
    retrieval_metrics,
    run_arms,
)
from ledger_rag.evaluation.datasets.schema import QAItem

FIXTURE = Path(__file__).parent.parent / "fixtures" / "golden_financial_qa.json"


def test_parse_quantity_units_and_signs() -> None:
    assert parse_quantity("$1,234.5 million").value == 1_234_500_000  # type: ignore[union-attr]
    assert parse_quantity("(1,234)").value == -1234  # type: ignore[union-attr]
    assert parse_quantity("-5.2%").value == Decimal("-5.2")  # type: ignore[union-attr]
    bps = parse_quantity("75 bps")
    assert bps is not None and bps.kind == "percent" and bps.value == pytest.approx(0.75)
    assert parse_quantity("decrease of 12%").value == -12  # type: ignore[union-attr]
    assert parse_quantity("an increase of 12%").value == 12  # type: ignore[union-attr]
    assert parse_quantity("12% and 15%") is None and parse_quantity("n/a") is None
    assert parse_quantity("ANSWER 3.5 billion [C2]").value == 3_500_000_000  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("prediction", "gold", "scale", "exact", "tolerant", "diagnostic"),
    [
        ("11.8%", "11.8%", None, True, True, None),
        ("11.9%", "11.8%", None, False, True, None),
        ("11.8", "11.8%", None, True, True, None),  # unitless read as points
        ("0.118", "11.8%", None, False, False, "percent_scale_error"),
        ("1180%", "11.8%", None, False, False, "percent_scale_error"),
        ("-11.8%", "11.8%", None, False, False, "sign_error"),
        ("$150.4 million", "$150.4 million", None, True, True, None),
        ("$150,400,000", "$150.4 million", None, True, True, None),
        ("150.4", "$150.4 million", None, True, True, None),  # TAT-QA scale convention
        ("$150,400 million", "$150.4 million", None, False, False, "scale_error"),
        ("$150.4 billion", "$150.4 million", None, False, False, "scale_error"),
        ("55100", "55,100", "thousand", True, True, None),
        ("$55,100 thousand", "55,100", "thousand", True, True, None),
        ("$55.1 million", "55,100", "thousand", True, True, None),
        ("(450)", "-450", None, True, True, None),
        ("450", "(450)", None, False, False, "sign_error"),
        ("74 bps", "0.74%", None, True, True, None),
        ("0.74%", "74 bps", None, True, True, None),
        ("12%", "$12", None, False, False, "unit_error"),
        ("1.5", "12%", None, False, False, None),
        ("23.0", "23.0%", "percent", True, True, None),
    ],
)
def test_numeric_match_normalizes_scale_percent_and_sign(
    prediction: str,
    gold: str,
    scale: str | None,
    exact: bool,
    tolerant: bool,
    diagnostic: str | None,
) -> None:
    result = numeric_match(prediction, gold, scale=scale)
    assert (result.exact, result.tolerant) == (exact, tolerant)
    if diagnostic:
        assert diagnostic in result.diagnostics
    elif not exact:
        assert not set(result.diagnostics) & {"sign_error", "scale_error", "percent_scale_error"}


def test_numeric_match_unparsed_and_sign_insensitive() -> None:
    assert numeric_match("many", "5").diagnostics == ("unparsed",)
    assert numeric_match("-5", "5", sign_insensitive=True).exact
    # Exact rounds to the gold's precision (as FinQA does); tolerant adds a relative band.
    assert numeric_match("5.04", "5").exact
    assert not numeric_match("5.04", "5.00").exact and numeric_match("5.04", "5.00").tolerant
    assert not numeric_match("5.3", "5.00", rel_tol=0.01).tolerant


def item(
    identifier: str,
    *,
    gold: str = "10%",
    relevant: tuple[str, ...] = ("d1",),
    answerable: bool = True,
    cluster: str | None = None,
    split: str = "dev",
) -> BenchmarkItem:
    return BenchmarkItem(
        id=identifier,
        benchmark="golden",
        split=split,
        question="q?",
        gold_answer=gold,
        answer_type="percent",
        gold_doc_ids=list(relevant),
        answerable=answerable,
        cluster=cluster or identifier,
    )


def test_answer_correct_handles_abstention_and_text() -> None:
    assert not answer_correct(item("a"), BenchmarkPrediction(item_id="a", abstained=True)).exact
    unanswerable = item("u", answerable=False)
    assert answer_correct(unanswerable, BenchmarkPrediction(item_id="u", abstained=True)).exact
    assert not answer_correct(unanswerable, BenchmarkPrediction(item_id="u", answer="5")).exact
    span = BenchmarkItem(
        id="s",
        benchmark="tatqa",
        split="dev",
        question="q",
        gold_answer="Net income",
        answer_type="span",
        cluster="c",
    )
    assert answer_correct(span, BenchmarkPrediction(item_id="s", answer="the net income.")).exact
    multi = span.model_copy(update={"answer_type": "multi_span", "gold_answer": "Cash | Debt"})
    assert answer_correct(multi, BenchmarkPrediction(item_id="s", answer="debt | The Cash")).exact
    assert not answer_correct(multi, BenchmarkPrediction(item_id="s", answer="Cash")).exact


def test_retrieval_metrics_exact_values() -> None:
    metrics = retrieval_metrics(["x", "a", "y", "b", "a"], {"a", "b"}, ks=(1, 2, 4))
    assert metrics["recall@1"] == 0 and metrics["hit@1"] == 0
    assert metrics["recall@2"] == 0.5 and metrics["hit@2"] == 1
    assert metrics["recall@4"] == 1.0
    assert metrics["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert metrics["ndcg@4"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert retrieval_metrics(["a"], {"a"}, ks=(1,)) == {
        "recall@1": 1.0,
        "hit@1": 1.0,
        "ndcg@1": 1.0,
        "mrr": 1.0,
    }
    assert all(v is None for v in retrieval_metrics(["a"], set(), ks=(1,)).values())
    assert retrieval_metrics([], {"a"}, ks=(3,))["mrr"] == 0.0


def test_citation_metrics() -> None:
    assert citation_metrics(["a", "x", "a"], {"a", "b"}) == {
        "citation_precision": 0.5,
        "citation_recall": 0.5,
    }
    assert citation_metrics([], {"a"}) == {"citation_precision": None, "citation_recall": 0.0}
    assert citation_metrics(["a"], set()) == {"citation_precision": None, "citation_recall": None}


def test_calibration_metrics_known_values() -> None:
    perfect = calibration_metrics([1.0, 1.0, 0.0, 0.0], [True, True, False, False])
    assert perfect["ece"] == 0 and perfect["brier"] == 0 and perfect["aurc"] == 0.2083
    overconfident = calibration_metrics([0.9] * 4, [True, False, False, False])
    assert overconfident["ece"] == pytest.approx(0.65)
    assert overconfident["brier"] == pytest.approx((0.01 + 3 * 0.81) / 4)
    ranked = calibration_metrics(
        [0.9, 0.8, 0.3, 0.2], [True, True, False, True], coverages=(0.5, 1.0)
    )
    assert ranked["selective"] == {"0.50": 1.0, "1.00": 0.75}
    assert calibration_metrics([], [])["ece"] is None
    with pytest.raises(ValueError):
        calibration_metrics([1.2], [True])
    with pytest.raises(ValueError):
        calibration_metrics([0.5], [True, False])


def test_abstention_metrics() -> None:
    items = [item("a"), item("b"), item("u", answerable=False), item("v", answerable=False)]
    preds = [
        BenchmarkPrediction(item_id="a", abstained=True),
        BenchmarkPrediction(item_id="b", answer="1"),
        BenchmarkPrediction(item_id="u", abstained=True),
        BenchmarkPrediction(item_id="v", answer="2"),
    ]
    assert abstention_metrics(items, preds) == {
        "abstain_rate": 0.5,
        "abstain_rate_answerable": 0.5,
        "abstain_rate_unanswerable": 0.5,
        "abstention_precision": 0.5,
        "abstention_recall": 0.5,
    }
    assert abstention_metrics([], []) == dict.fromkeys(
        (
            "abstain_rate",
            "abstain_rate_answerable",
            "abstain_rate_unanswerable",
            "abstention_precision",
            "abstention_recall",
        )
    )


def test_evaluate_arm_counts_missing_predictions_as_abstentions() -> None:
    items = [item("a", gold="10%"), item("b", gold="20%")]
    arm = evaluate_arm(
        "x",
        items,
        {"a": BenchmarkPrediction(item_id="a", answer="10%", retrieved_ids=["d1"], confidence=0.9)},
        samples=50,
    )
    assert arm.summary["exact"]["mean"] == 0.5 and arm.n_items == 2
    assert arm.rows["b"]["exact"] == 0 and arm.diagnostics == {"abstained": 1}
    with pytest.raises(ValueError, match="unknown"):
        evaluate_arm("x", items, {"zzz": BenchmarkPrediction(item_id="zzz")})
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_arm("x", [items[0], items[0]], {})


def test_compare_arms_paired_delta() -> None:
    items = [item(str(i), cluster=f"c{i % 3}") for i in range(6)]
    good = {i.id: BenchmarkPrediction(item_id=i.id, answer="10%") for i in items}
    bad = {i.id: BenchmarkPrediction(item_id=i.id, answer="11%") for i in items}
    first = evaluate_arm("bad", items, bad, samples=100)
    second = evaluate_arm("good", items, good, samples=100)
    delta = compare_arms(first, second, metrics=("exact",), samples=100)["exact"]
    assert delta["delta"] == 1.0 and delta["clusters"] == 3 and delta["ci95"] == [1.0, 1.0]


def test_adapters_normalize_upstream_schemas() -> None:
    finqa = from_finqa(
        {
            "id": "AAPL/2017/page_1.pdf-2",
            "filename": "AAPL/2017/page_1.pdf",
            "qa": {
                "question": "growth?",
                "answer": "14.1%",
                "program": "divide(a, b)",
                "gold_inds": {"text_1": "x", "table_2": "y"},
            },
        }
    )
    assert finqa.gold_unit_ids == [
        "AAPL/2017/page_1.pdf#table_2",
        "AAPL/2017/page_1.pdf#text_1",
    ]
    assert finqa.cluster == "AAPL/2017" and finqa.answer_type == "percent"
    tatqa = from_tatqa(
        {"table": {"uid": "T1"}},
        {
            "uid": "Q1",
            "question": "total?",
            "answer": ["5", "6"],
            "answer_type": "multi-span",
            "scale": "million",
            "rel_paragraphs": [1],
        },
    )
    assert tatqa.answer_type == "multi_span" and tatqa.gold_answer == "5 | 6"
    assert tatqa.gold_unit_ids == ["tatqa/T1#p1"] and tatqa.scale == "million"
    doc = from_docfinqa({"Question": "Net income?", "Answer": "$5.0 million", "context": "..."})
    assert doc.benchmark == "docfinqa" and doc.gold_doc_ids[0].startswith("doc-")
    assert (
        from_docfinqa({"q": "x", "gold": "1", "filing": "MSFT/2020/10k"}, benchmark="secqa").cluster
        == "MSFT/2020"
    )
    with pytest.raises(ValueError):
        from_docfinqa({"answer": "1"})
    converted = from_qa_item(
        QAItem(
            id="x",
            dataset="tatqa",
            split="dev",
            question="q",
            answer="1",
            answer_type="number",
            gold_document_ids=["tatqa/T9"],
            license="CC",
            usage="eval_only",
        )
    )
    assert converted.cluster == "tatqa/T9" and converted.benchmark == "tatqa"


def test_report_labels_provenance_and_test_split() -> None:
    items = [item("a", split="test"), item("b")]
    preds = {
        "base": {i.id: BenchmarkPrediction(item_id=i.id, answer="10%") for i in items},
        "alt": {i.id: BenchmarkPrediction(item_id=i.id, answer="9%") for i in items},
    }
    report = build_report(items, preds, provenance="reported", title="T", samples=50)
    assert "warning" in report and report["baseline"] == "base"
    markdown = render_markdown(report)
    assert "REPORTED" in markdown and "Warning" in markdown and "`alt`" in markdown
    assert json.loads(render_json(report))["provenance"] == "reported"
    with pytest.raises(ValueError):
        build_report(items, {}, provenance="fixture", title="T")
    with pytest.raises(ValueError):
        build_report(items, preds, provenance="fixture", title="T", baseline="nope")


# ------------------------------------------------------------------ golden fixture


def test_table_rows_parser() -> None:
    assert table_rows("text\n| a | b |\n|---|---|\n| 1 | 2 |") == [["a", "b"], ["1", "2"]]


def test_golden_gold_programs_reproduce_gold_answers() -> None:
    """Every recorded correct sample must score exactly against its gold answer."""
    from ledger_rag.evaluation.official.finqa import execute
    from ledger_rag.reasoning.expression import compile_expression

    fixture = load_golden(FIXTURE)
    seen = 0
    for entry in fixture.items:
        if not entry.answerable:
            continue
        outcomes = []
        for sample in fixture.samples[entry.id]:
            value = execute(compile_expression(str(sample["program"])).text, []).value
            assert isinstance(value, float)
            outcomes.append(
                numeric_match(str(sample["answer"]), entry.gold_answer, scale=entry.scale)
            )
        assert any(o.exact for o in outcomes), entry.id
        seen += 1
    assert seen == sum(i.answerable for i in fixture.items) == len(fixture.items) - 1


def test_golden_fixture_is_synthetic_and_documents_are_valid() -> None:
    raw = json.loads(FIXTURE.read_text())
    assert "Synthetic" in raw["_note"]
    fixture = load_golden(FIXTURE)
    assert {d.tenant_id for d in fixture.documents} == {"golden"}
    assert all(d.published_at <= date(2025, 1, 1) for d in fixture.documents)
    assert len({i.id for i in fixture.items}) == len(fixture.items)
    for entry in fixture.items:
        assert set(entry.gold_doc_ids) <= {d.id for d in fixture.documents}


async def test_golden_ablation_end_to_end() -> None:
    fixture = load_golden(FIXTURE)
    predictions = await run_golden(fixture)
    assert tuple(predictions) == ARMS
    report = build_report(
        fixture.items,
        predictions,
        provenance="fixture",
        title="Golden",
        baseline=ARMS[0],
        samples=300,
    )
    arms = report["arms"]
    exact = {name: arms[name]["metrics"]["exact"]["mean"] for name in ARMS}
    # Each reasoning stage is wired: voting and unit verification only help on this fixture.
    assert exact["greedy_bm25"] < exact["vote_bm25"] < exact["vote_verified_bm25"] == 1.0
    assert exact["vote_verified_boost"] == 1.0
    assert arms["vote_verified_bm25"]["error_diagnostics"] == {}
    assert "scale_error" in arms["vote_bm25"]["error_diagnostics"]
    # The table boost improves ranking quality (MRR, NDCG) and citation precision, not recall.
    mrr = {name: arms[name]["metrics"]["mrr"]["mean"] for name in ARMS}
    assert mrr["vote_verified_boost"] > mrr["vote_verified_bm25"]
    assert arms["vote_verified_boost"]["metrics"]["recall@3"]["mean"] == 1.0
    cites = {name: arms[name]["metrics"]["citation_precision"] for name in ARMS}
    assert cites["vote_verified_boost"]["mean"] > cites["vote_verified_bm25"]["mean"]
    assert arms["vote_verified_boost"]["delta_vs_baseline"]["exact"]["ci95"][0] > 0
    # Abstention: the unanswerable item is refused by every arm, answerable ones never.
    for name in ARMS:
        absn = arms[name]["abstention"]
        assert absn["abstain_rate_answerable"] == 0.0
        assert absn["abstain_rate_unanswerable"] == absn["abstention_recall"] == 1.0
        assert absn["abstention_precision"] == 1.0
        assert 0 <= arms[name]["calibration"]["ece"] <= 1
    assert "FIXTURE" in render_markdown(report)
    # Deterministic: the same inputs give byte-identical JSON.
    again = build_report(
        fixture.items,
        await run_golden(fixture),
        provenance="fixture",
        title="Golden",
        baseline=ARMS[0],
        samples=300,
    )
    assert render_json(again) == render_json(report)


async def test_golden_retrieval_never_leaks_other_tenants() -> None:
    fixture = load_golden(FIXTURE)
    predictions = await run_golden(fixture)
    known = {d.id for d in fixture.documents}
    for arm in predictions.values():
        for prediction in arm.values():
            assert set(prediction.retrieved_ids) <= known


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("1.5", "2"),
        ("14.4%", "14%"),
        ("$5.4 million", "$5 million"),
        ("5.5", "5"),
        ("5.04", "5.00"),
    ],
)
def test_exact_is_never_looser_than_tolerant(prediction: str, gold: str) -> None:
    result = numeric_match(prediction, gold)
    assert not result.exact
    assert result.exact <= result.tolerant


def test_exact_requires_half_unit_and_relative_tolerance() -> None:
    assert numeric_match("5.04", "5").exact
    assert numeric_match("14.04%", "14%").exact
    # Within the gold's precision but outside a tight relative tolerance: not exact.
    tight = numeric_match("1.4", "1", rel_tol=0.01)
    assert not tight.exact and not tight.tolerant
    # Wide tolerance still cannot exceed half a unit for exact.
    wide = numeric_match("5.6", "5", rel_tol=0.5)
    assert wide.tolerant and not wide.exact
    for prediction, gold in (("1.5", "2"), ("14.4%", "14%"), ("2.0", "2.04"), ("7", "7.4")):
        for tolerance in (0.001, 0.01, 0.1, 1.0):
            result = numeric_match(prediction, gold, rel_tol=tolerance)
            assert result.tolerant or not result.exact


def test_bare_gold_accepts_prediction_before_its_scale_word() -> None:
    result = numeric_match("$380 million", "380")
    assert result.exact and result.diagnostics == ()
    assert numeric_match("$380 million", "380", scale="million").exact
    assert numeric_match("$380,000,000", "380").diagnostics == ("scale_error",)
    # A scaled gold still rejects a wrong scale.
    assert numeric_match("$380 billion", "$380 million").diagnostics == ("scale_error",)


def test_prose_direction_words_only_sign_signed_answers() -> None:
    assert numeric_match("Revenue fell to 5.2", "5.2").exact
    assert numeric_match("There was a loss of 5.2", "5.2", question="What was it?").exact
    assert numeric_match("Revenue decreased by 5.2", "-5.2").exact
    flipped = numeric_match("Revenue decreased by 5.2", "5.2", question="What was the change?")
    assert not flipped.exact and "sign_error" in flipped.diagnostics
    assert numeric_match("Revenue decreased by 5.2", "-5.2", question="What is x?").exact
    assert parse_quantity("fell 5", infer_sign=False).value == Decimal(5)  # type: ignore[union-attr]
    assert parse_quantity("fell 5").value == Decimal(-5)  # type: ignore[union-attr]
    assert parse_quantity("-5", infer_sign=False).value == Decimal(-5)  # type: ignore[union-attr]


def test_answer_correct_passes_the_question_to_sign_inference() -> None:
    plain = item("p", gold="5.2")
    assert answer_correct(plain, BenchmarkPrediction(item_id="p", answer="fell to 5.2")).exact
    asked = plain.model_copy(update={"question": "What was the net change in revenue?"})
    assert not answer_correct(asked, BenchmarkPrediction(item_id="p", answer="fell to 5.2")).exact


def test_calibration_ignores_correct_abstentions() -> None:
    items = [item(f"a{i}", gold="10%") for i in range(5)]
    items += [item(f"u{i}", answerable=False) for i in range(5)]
    preds = {
        i.id: BenchmarkPrediction(item_id=i.id, answer="10%", confidence=1.0) for i in items[:5]
    }
    preds.update({i.id: BenchmarkPrediction(item_id=i.id, abstained=True) for i in items[5:]})
    arm = evaluate_arm("perfect", items, preds, samples=50)
    assert arm.calibration["n"] == 5
    assert arm.calibration["ece"] == 0.0 and arm.calibration["brier"] == 0.0
    assert arm.calibration["selective"]["1.00"] == 1.0
    assert arm.abstention["abstention_precision"] == 1.0
    assert arm.abstention["abstention_recall"] == 1.0
    assert arm.abstention["abstain_rate"] == 0.5
    # Wrong confident answers are still penalized; abstentions stay out of the average.
    preds["a0"] = BenchmarkPrediction(item_id="a0", answer="99%", confidence=1.0)
    worse = evaluate_arm("worse", items, preds, samples=50)
    assert worse.calibration["n"] == 5 and worse.calibration["brier"] == pytest.approx(0.2)
    # An arm that abstains on everything has no answered items to calibrate.
    silent = evaluate_arm("silent", items, {}, samples=50)
    assert silent.calibration["n"] == 0 and silent.calibration["ece"] is None
    assert silent.abstention["abstention_precision"] == 0.5


def test_run_arms_passes_a_frozen_gold_stripped_view() -> None:
    gold = BenchmarkItem(
        id="g",
        benchmark="finqa",
        split="dev",
        question="What was revenue?",
        gold_answer="42",
        program="add(40, 2)",
        gold_doc_ids=["d1"],
        gold_unit_ids=["d1#1"],
        cluster="d1",
    )
    seen: list[BenchmarkQuery] = []

    def arm(query: BenchmarkQuery) -> BenchmarkPrediction:
        seen.append(query)
        assert not hasattr(query, "gold_answer")
        return BenchmarkPrediction(item_id=query.id, answer="x")

    out = run_arms([gold], {"a": arm})
    assert out["a"]["g"].answer == "x"
    (query,) = seen
    assert set(query.model_dump()) == {"id", "question", "benchmark", "split"}
    dumped = query.model_dump_json()
    assert "42" not in dumped and "add(40" not in dumped and "d1" not in dumped
    with pytest.raises(ValueError):
        query.question = "tampered"  # type: ignore[misc]
    with pytest.raises(ValueError):
        BenchmarkQuery(  # type: ignore[call-arg]
            id="g", question="q", benchmark="finqa", split="dev", gold_answer="42"
        )


def test_vote_treats_unparseable_samples_as_invalid_and_pairs_answers() -> None:
    entry = item("v", gold="10%")
    samples: tuple[dict[str, str | None], ...] = (
        {"program": "not a ( valid program", "answer": "junk"},
        {"program": "20 / 2", "answer": "10%"},
        {"program": "20 / 2", "answer": "ten percent"},
        {"program": "20 / 4", "answer": "5%"},
    )
    answer, abstained, agreement = _vote(entry, samples, None)
    # The winning program replays the first sample that stated it, in both stages.
    assert (answer, abstained) == ("10%", False)
    assert agreement == pytest.approx(2 / 4)
    everything_bad: tuple[dict[str, str | None], ...] = ({"program": "((", "answer": "x"},)
    assert _vote(entry, everything_bad, None) == ("", True, 0.0)
