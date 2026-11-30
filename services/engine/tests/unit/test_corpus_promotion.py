"""Incremental builds and the retrieval-quality promotion gate."""

import json
from datetime import date
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Document, Hit
from ledger_rag.corpus import cli
from ledger_rag.corpus.index import GATE_FAILED, IndexRegistry, PromotionError
from ledger_rag.corpus.pipeline import build, plan, store_settings
from ledger_rag.corpus.promotion import (
    Diff,
    GateRejected,
    GoldenCase,
    GoldenResult,
    GoldenSet,
    check_gate,
    diff_documents,
    evaluate_golden,
    isolation_violations,
    load_golden,
    ndcg_at_k,
    promote_gated,
    recall_at_k,
    reciprocal_rank,
)
from ledger_rag.corpus.spec import CorpusSpec, GateSpec
from ledger_rag.retrieval.memory import MemoryRetriever
from ledger_rag.retrieval.qdrant import INCONSISTENT_ACL, QdrantRetriever, RetrievalError

MODEL = "test-org/test-embedding"
DIMS = 32
TOPICS = ["alpha revenue", "beta margin", "gamma cash", "delta debt", "omega leases"]


def make_spec(**overrides: Any) -> CorpusSpec:
    raw: dict[str, Any] = {
        "id": "filings",
        "description": "Test filings",
        "tenant": "acme",
        "source": {"kind": "jsonl", "path": "filings.jsonl"},
        "embedding": {"model": MODEL, "revision": "a" * 40, "dimensions": DIMS},
        "index": {"alias": "filings_idx", "keep_builds": 3},
        "gate": {"golden": "golden.json", "k": 3, "min_ndcg": 0.5, "min_recall": 0.5,
                 "max_regression": 0.05},
    }  # fmt: skip
    raw.update(overrides)
    return CorpusSpec.model_validate(raw)


def doc(n: int, *, text: str | None = None, groups: list[str] | None = None,
        published: date = date(2024, 6, 1), tenant: str = "acme") -> Document:  # fmt: skip
    topic = TOPICS[n % len(TOPICS)]
    return Document(
        id=f"doc-{n}",
        tenant_id=tenant,
        title=f"Filing {n}",
        text=text or f"The {topic} figure{n} for unit{n} was {n * 10} million in 2024.",
        source=f"https://filings.test/{n}",
        published_at=published,
        allowed_groups=groups or [],
    )


class Embedder:
    """Counts texts embedded so tests can prove reuse."""

    def __init__(self) -> None:
        self.texts = 0

    def client(self) -> httpx.AsyncClient:
        def handle(request: httpx.Request) -> httpx.Response:
            inputs = json.loads(request.content)["input"]
            self.texts += len(inputs)
            rows = [
                {"index": i, "embedding": [1.0 + (len(t) % 7) / 10] * DIMS}
                for i, t in enumerate(inputs)
            ]
            return httpx.Response(200, json={"model": MODEL, "data": rows})

        return httpx.AsyncClient(transport=httpx.MockTransport(handle))


async def make_store(
    spec: CorpusSpec, collection: str, client: AsyncQdrantClient, embedder: Embedder
) -> QdrantRetriever:
    base = Settings(
        demo_token=SecretStr("demo-test-token"),
        embedding_api_key=SecretStr("embedding-secret"),
        embedding_base_url="https://embedding.test/v1/",
    )
    store = QdrantRetriever(store_settings(base, spec, collection))
    await store._client.close()
    store._client = client
    await store._embedding_client.aclose()
    store._embedding_client = embedder.client()
    return store


@pytest.fixture
def client() -> AsyncQdrantClient:
    return AsyncQdrantClient(":memory:")


# --- metrics and isolation -------------------------------------------------------------


def test_ranking_metrics() -> None:
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, ["a", "c", "z"], 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, ["c"], 3) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["d"], 3) == 0.0
    assert ndcg_at_k(ranked, ["a"], 3) == 1.0
    assert ndcg_at_k(ranked, ["b"], 3) == pytest.approx(0.6309297536)
    assert ndcg_at_k(["x", "y"], ["a"], 3) == 0.0
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0


def hit(document: Document) -> Hit:
    from ledger_rag.ingestion.chunking import chunk_document

    return Hit(chunk=chunk_document(document)[0], score=1.0)


def test_isolation_violation_codes() -> None:
    case = GoldenCase(id="c", question="q", tenant_id="acme", groups=["g1"],
                      as_of=date(2024, 1, 1), forbidden=["doc-9"])  # fmt: skip
    clean = doc(1, published=date(2023, 1, 1), groups=["g1"])
    assert isolation_violations(case, [hit(clean)]) == []
    bad = [
        hit(doc(2, tenant="other", published=date(2023, 1, 1))),
        hit(doc(3, groups=["secret"], published=date(2023, 1, 1))),
        hit(doc(4, published=date(2024, 6, 1))),
        hit(doc(9, published=date(2023, 1, 1))),
    ]
    assert isolation_violations(case, bad) == [
        "acl_leak", "as_of_leak", "forbidden_document", "tenant_leak",
    ]  # fmt: skip
    empty = GoldenCase(id="e", question="q", tenant_id="acme", expect_empty=True)
    assert isolation_violations(empty, [hit(doc(1))]) == ["unexpected_hits"]


def test_golden_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        GoldenCase(id="x", question="q", tenant_id="t")  # no expectation
    with pytest.raises(ValueError):
        GoldenCase(id="x", question="q", tenant_id="t", relevant=["a"], expect_empty=True)
    with pytest.raises(ValueError, match="unique"):
        GoldenSet(cases=[GoldenCase(id="a", question="q", tenant_id="t", relevant=["d"])] * 2)
    with pytest.raises(ValueError, match="relevant"):
        GoldenSet(cases=[GoldenCase(id="a", question="q", tenant_id="t", expect_empty=True)])
    path = tmp_path / "g.json"
    path.write_text(
        '{"cases":[{"id":"a","question":"alpha","tenant_id":"acme","relevant":["doc-0"]}]}'
    )
    golden, digest = load_golden(path)
    assert golden.cases[0].id == "a" and len(digest) == 64
    path.write_text('{"cases":[{"id":"a","question":"SECRET TEXT","tenant_id":"acme"}]}')
    with pytest.raises(ValueError) as error:
        load_golden(path)
    assert "SECRET" not in str(error.value)
    with pytest.raises(ValueError):
        make_spec(gate={"golden": "../x.json"})


GOLDEN = GoldenSet(
    cases=[
        GoldenCase(id="rev", question="alpha revenue figure0", tenant_id="acme",
                   relevant=["doc-0"]),
        GoldenCase(id="margin", question="beta margin figure1", tenant_id="acme",
                   relevant=["doc-1"]),
        GoldenCase(id="acl", question="gamma cash figure2", tenant_id="acme", groups=["staff"],
                   relevant=["doc-2"], forbidden=["doc-7"]),
        GoldenCase(id="tenant", question="alpha revenue", tenant_id="stranger", expect_empty=True),
        GoldenCase(id="asof", question="delta debt figure3", tenant_id="acme",
                   as_of=date(2024, 1, 1), expect_empty=True),
    ]
)  # fmt: skip


async def memory_store(documents: list[Document]) -> MemoryRetriever:
    from ledger_rag.ingestion.chunking import chunk_document

    store = MemoryRetriever()
    await store.upsert([c for d in documents for c in chunk_document(d)])
    return store


CORPUS = [doc(0), doc(1), doc(2, groups=["staff"]), doc(3), doc(7, groups=["legal"])]


async def test_evaluate_golden_perfect_and_isolated() -> None:
    result = await evaluate_golden(await memory_store(CORPUS), GOLDEN, 3)
    assert result.metrics == {"ndcg": 1.0, "mrr": 1.0, "recall": 1.0}
    assert (result.cases, result.scored, result.isolation_cases) == (5, 3, 3)
    assert result.violations == []


async def test_evaluate_golden_rejects_k_above_the_retrieval_ceiling() -> None:
    store = await memory_store(CORPUS)
    with pytest.raises(ValueError, match="k must be between"):
        await evaluate_golden(store, GOLDEN, 11)
    with pytest.raises(ValueError, match="k must be between"):
        await evaluate_golden(store, GOLDEN, 0)


class Leaky(MemoryRetriever):
    """A retriever that ignores the ACL: the gate must catch it independently."""

    async def search(self, query: Any, principal: Any) -> list[Hit]:
        everyone = principal.model_copy(update={"groups": ["staff", "legal"]})
        return await super().search(query, everyone)


async def test_gate_catches_acl_leak_even_when_relevance_is_perfect() -> None:
    from ledger_rag.ingestion.chunking import chunk_document

    store = Leaky()
    extra = doc(8, groups=["legal"], text="gamma cash figure2 forbidden")
    await store.upsert([c for d in [*CORPUS, extra] for c in chunk_document(d)])
    leaky = GoldenSet(cases=[GoldenCase(id="acl", question="gamma cash figure2", tenant_id="acme",
                                        groups=["nobody"], relevant=["doc-2"])])  # fmt: skip
    result = await evaluate_golden(store, leaky, 3)
    assert {v["code"] for v in result.violations} == {"acl_leak"}
    report = check_gate(GateSpec(golden="g.json"), result, None, golden_sha256="x")
    assert not report.passed


def result(**metrics: float) -> GoldenResult:
    return GoldenResult({"ndcg": 0.9, "mrr": 0.9, "recall": 0.9} | metrics, 10, 10, 2, [])


def test_check_gate_floors_and_regressions() -> None:
    gate = GateSpec(golden="g.json", min_ndcg=0.8, min_mrr=0.8, min_recall=0.95,
                    max_regression=0.05)  # fmt: skip
    codes = lambda r: sorted(v["code"] for v in r.violations)  # noqa: E731
    report = check_gate(gate, result(), None, golden_sha256="s")
    assert codes(report) == ["below_min_recall"]
    ok = check_gate(gate, result(recall=0.96), result(recall=0.96), golden_sha256="s")
    assert ok.passed and ok.baseline is not None
    slipped = check_gate(
        gate, result(recall=0.96, ndcg=0.84), result(recall=0.96), golden_sha256="s"
    )
    assert codes(slipped) == ["regression_ndcg"]  # 0.96 -> 0.84 exceeds 0.05
    within = check_gate(
        gate, result(recall=0.96, ndcg=0.92), result(recall=0.96), golden_sha256="s"
    )
    assert within.passed
    edge = check_gate(gate, result(recall=0.96, ndcg=0.85), result(recall=0.96, ndcg=0.90),
                      golden_sha256="s")  # fmt: skip
    assert edge.passed  # a drop of exactly max_regression is allowed


# --- incremental diff --------------------------------------------------------------------


def base_index(
    documents: list[Document], profile: str = "v1"
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    from ledger_rag.ingestion.chunking import chunk_document

    index: dict[str, dict[str, str]] = {}
    acls: dict[str, list[str]] = {}
    for document in documents:
        for chunk in chunk_document(document, profile=profile):  # type: ignore[arg-type]
            index.setdefault(document.id, {})[chunk.id] = chunk.document_version
        acls[document.id] = document.allowed_groups
    return index, acls


def test_diff_classifies_added_modified_deleted_unchanged_and_acl() -> None:
    before = [doc(1), doc(2), doc(3), doc(4)]
    index, acls = base_index(before)
    after = [
        doc(1),  # unchanged
        doc(2, text="Restated revenue for unit2 was 99 million in 2024."),  # modified
        doc(4, groups=["legal"]),  # ACL-only change: vectors reusable, payload rewritten
        doc(5),  # added; doc-3 deleted
    ]
    diff = diff_documents(after, index, base_acl=acls)
    assert isinstance(diff, Diff)
    assert (diff.added, diff.modified, diff.deleted) == (("doc-5",), ("doc-2",), ("doc-3",))
    assert diff.unchanged == ("doc-1", "doc-4") and diff.acl_changed == ("doc-4",)
    assert diff.changed and len(diff.reusable_chunks) == 2
    assert not diff_documents(before, index, base_acl=acls).changed
    published = [doc(1, published=date(2025, 1, 1))]  # publication date is part of the version
    assert diff_documents(published, {"doc-1": index["doc-1"]}).modified == ("doc-1",)


def test_diff_summary_lists_ids_not_content() -> None:
    index, _ = base_index([doc(1)])
    summary = diff_documents([doc(1, text="SECRET new text")], index).summary()
    assert summary["modified"] == ["doc-1"] and "SECRET" not in json.dumps(summary)


# --- Qdrant integration ------------------------------------------------------------------


async def build_id(
    spec: CorpusSpec, client: AsyncQdrantClient, embedder: Embedder, name: str,
    documents: list[Document], **kw: Any,
) -> dict[str, Any]:  # fmt: skip
    store = await make_store(spec, spec.build_collection(name), client, embedder)
    return await build(plan(spec, documents), store, build_id=name,
                       registry=IndexRegistry(client), **kw)  # fmt: skip


async def test_incremental_build_reuses_unchanged_vectors(client: AsyncQdrantClient) -> None:
    spec = make_spec(gate=None)
    embedder = Embedder()
    docs = [doc(n) for n in range(1, 5)]
    first = await build_id(spec, client, embedder, "20261101t000000_aaaaaa", docs)
    assert first["status"] == "verified" and first["reused_chunks"] == 0
    full_cost = embedder.texts
    assert full_cost == first["chunks"]

    embedder.texts = 0
    changed = [*docs[:3], doc(4, text="Restated unit4 revenue was 1 million in 2024."), doc(9)]
    second = await build_id(spec, client, embedder, "20261102t000000_bbbbbb", changed,
                            base="filings_idx__20261101t000000_aaaaaa")  # fmt: skip
    assert second["diff"]["modified"] == ["doc-4"] and second["diff"]["added"] == ["doc-9"]
    assert second["diff"]["deleted"] == []
    assert second["reused_chunks"] == 3 and embedder.texts == 2  # only doc-4 and doc-9 embedded
    assert all(r["passed"] for r in second["reports"])  # readback verified the copied vectors
    store = await make_store(spec, "filings_idx__20261102t000000_bbbbbb", client, embedder)
    payloads = [p for p, _ in await store.sample_points(10)]
    assert {p["build_id"] for p in payloads} == {"20261102t000000_bbbbbb"}


async def test_incremental_build_carries_acl_change_and_drops_deleted(
    client: AsyncQdrantClient,
) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", [doc(1), doc(2)])
    embedder.texts = 0
    base = "filings_idx__20261101t000000_aaaaaa"
    second = await build_id(spec, client, embedder, "20261102t000000_bbbbbb",
                            [doc(1, groups=["legal"])], base=base)  # fmt: skip
    assert second["diff"]["acl_changed"] == ["doc-1"] and second["diff"]["deleted"] == ["doc-2"]
    assert embedder.texts == 0
    store = await make_store(spec, "filings_idx__20261102t000000_bbbbbb", client, embedder)
    payloads = [p for p, _ in await store.sample_points(10)]
    assert {p["document_id"] for p in payloads} == {"doc-1"}
    assert all(p["allowed_groups"] == ["legal"] for p in payloads)


async def test_chunk_index_flags_documents_whose_chunks_disagree_on_acl(
    client: AsyncQdrantClient,
) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    long_text = " ".join(f"Sentence {i} about revenue and margin." for i in range(400))
    docs = [doc(1, text=long_text), doc(2)]
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", docs)
    name = "filings_idx__20261101t000000_aaaaaa"
    store = await make_store(spec, name, client, embedder)
    index, acls = await store.chunk_index(name, "acme")
    assert len(index["doc-1"]) > 1 and acls["doc-1"] == []
    victim = sorted(index["doc-1"])[0]
    point = str(uuid5(NAMESPACE_URL, victim))
    await client.set_payload(name, payload={"allowed_groups": ["legal"]}, points=[point])
    index, acls = await store.chunk_index(name, "acme")
    assert acls["doc-1"] == [INCONSISTENT_ACL] and acls["doc-2"] == []
    diff = diff_documents(docs, index, base_acl=acls)
    assert diff.acl_changed == ("doc-1",) and diff.changed


async def test_read_dense_is_tenant_scoped_and_validates_vectors(
    client: AsyncQdrantClient,
) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", [doc(1)])
    name = "filings_idx__20261101t000000_aaaaaa"
    store = await make_store(spec, name, client, embedder)
    index, _ = await store.chunk_index(name, "acme")
    ids = sorted(index["doc-1"])
    vectors = await store.read_dense(name, ids, "acme")
    assert set(vectors) == set(ids) and all(len(v) == DIMS for v in vectors.values())
    with pytest.raises(RetrievalError, match="different tenant"):
        await store.read_dense(name, ids, "other-tenant")
    real = store._client.retrieve

    for bad in ([1.0] * (DIMS - 1), [float("nan")] * DIMS, ["x"] * DIMS, [1.0] * DIMS + [2.0]):

        async def corrupted(*args: Any, bad: list[Any] = bad, **kwargs: Any) -> Any:
            points = await real(*args, **kwargs)
            points[0].vector = {"dense": bad}
            return points

        store._client.retrieve = corrupted  # type: ignore[method-assign]
        with pytest.raises(RetrievalError, match="invalid dense vector"):
            await store.read_dense(name, ids, "acme")


async def test_append_staging_with_every_chunk_reused_embeds_nothing(
    client: AsyncQdrantClient,
) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", [doc(1), doc(2)])
    base = "filings_idx__20261101t000000_aaaaaa"
    store = await make_store(
        spec, spec.build_collection("20261102t000000_bbbbbb"), client, embedder
    )
    index, _ = await store.chunk_index(base, "acme")
    ids = [chunk for chunks in index.values() for chunk in chunks]
    dense = await store.read_dense(base, ids, "acme")
    chunks = [chunk for p in plan(spec, [doc(1), doc(2)]).chunks.values() for chunk in p]
    await store.create_empty_collection()
    embedder.texts = 0

    async def forbidden(texts: list[str]) -> list[list[float]]:
        raise AssertionError("nothing should be embedded")

    store._embed = forbidden  # type: ignore[method-assign]
    await store.append_staging(chunks, dense=dense)
    assert embedder.texts == 0
    assert await store.count_document("acme", "doc-1") > 0


async def test_unchanged_corpus_creates_no_collection(client: AsyncQdrantClient) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    docs = [doc(1), doc(2)]
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", docs)
    record = await build_id(spec, client, embedder, "20261102t000000_bbbbbb", docs,
                            base="filings_idx__20261101t000000_aaaaaa")  # fmt: skip
    assert record["status"] == "unchanged"
    assert not await client.collection_exists("filings_idx__20261102t000000_bbbbbb")


async def test_incremental_build_refuses_a_foreign_embedding_space(
    client: AsyncQdrantClient,
) -> None:
    spec, embedder = make_spec(gate=None), Embedder()
    await build_id(spec, client, embedder, "20261101t000000_aaaaaa", [doc(1)])
    other = make_spec(gate=None, embedding={"model": "test-org/other", "revision": "b" * 40,
                                            "dimensions": DIMS})  # fmt: skip
    with pytest.raises(RetrievalError, match="embedding identity"):
        await build_id(other, client, embedder, "20261102t000000_bbbbbb", [doc(1), doc(2)],
                       base="filings_idx__20261101t000000_aaaaaa")  # fmt: skip
    assert not await client.collection_exists("filings_idx__20261102t000000_bbbbbb")


# --- gated promotion and rollback ----------------------------------------------------------


async def serving(spec: CorpusSpec, client: AsyncQdrantClient, embedder: Embedder,
                  collection: str) -> QdrantRetriever:  # fmt: skip
    return await make_store(spec, collection, client, embedder)


async def test_gate_blocks_regressed_build_and_allows_good_one(client: AsyncQdrantClient) -> None:
    spec, embedder, registry = make_spec(), Embedder(), IndexRegistry(client)
    good_docs = [doc(n, groups=["staff"] if n == 2 else None) for n in range(0, 4)]
    golden = (GOLDEN, "g" * 64)
    first = await build_id(spec, client, embedder, "20261101t000000_aaaaaa", good_docs,
                           promote=True, golden=golden)  # fmt: skip
    assert first["status"] == "promoted" and first["gate"]["passed"]
    assert first["gate"]["golden_sha256"] == "g" * 64
    stored = await registry.record("filings_idx__20261101t000000_aaaaaa")
    assert stored is not None and stored["gate"]["metrics"]["recall"] == 1.0

    # Regressed build: the relevant documents are replaced by unrelated text.
    broken_docs = [doc(0, text="Nothing relevant zzz."), doc(1, text="Nothing relevant yyy."),
                   doc(2, groups=["staff"], text="Nothing relevant xxx."), doc(3)]  # fmt: skip
    base_store = await serving(spec, client, embedder, "filings_idx")
    with pytest.raises(GateRejected) as rejected:
        await build_id(spec, client, embedder, "20261102t000000_bbbbbb", broken_docs,
                       promote=True, golden=golden, baseline=base_store)  # fmt: skip
    codes = {v["code"] for v in rejected.value.report.violations}
    # Hybrid search on four documents still returns all of them in the top 3, so recall
    # holds; the ranking quality (NDCG/MRR) is what regressed.
    assert {"regression_ndcg", "regression_mrr"} <= codes
    assert await registry.current("filings_idx") == "filings_idx__20261101t000000_aaaaaa"
    blocked = await registry.record("filings_idx__20261102t000000_bbbbbb")
    assert blocked is not None and blocked["status"] == GATE_FAILED
    assert blocked["gate"]["passed"] is False
    with pytest.raises(PromotionError, match="not verified"):
        await registry.promote("filings_idx", "filings_idx__20261102t000000_bbbbbb")

    # A later, healthy build promotes and the failed one never becomes a rollback target.
    third = await build_id(spec, client, embedder, "20261103t000000_cccccc", good_docs,
                           promote=True, golden=golden, baseline=base_store)  # fmt: skip
    assert third["status"] == "promoted" and third["previous"].endswith("aaaaaa")
    assert await registry.rollback("filings_idx") == "filings_idx__20261101t000000_aaaaaa"


async def test_rollback_to_named_build_and_guards(client: AsyncQdrantClient) -> None:
    spec, embedder, registry = make_spec(gate=None), Embedder(), IndexRegistry(client)
    names = ["20261101t000000_aaaaaa", "20261102t000000_bbbbbb", "20261103t000000_cccccc"]
    for name in names:
        await build_id(spec, client, embedder, name, [doc(1)], promote=True)
    assert await registry.rollback("filings_idx", names[0]) == f"filings_idx__{names[0]}"
    assert await registry.current("filings_idx") == f"filings_idx__{names[0]}"
    with pytest.raises(PromotionError, match="already serving"):
        await registry.rollback("filings_idx", names[0])
    with pytest.raises(PromotionError, match="does not exist"):
        await registry.rollback("filings_idx", "nope")


async def test_promote_requires_golden_set_when_gate_defined(client: AsyncQdrantClient) -> None:
    spec, embedder = make_spec(), Embedder()
    with pytest.raises(ValueError, match="golden set"):
        await build_id(spec, client, embedder, "20261101t000000_aaaaaa", [doc(1)], promote=True)
    with pytest.raises(PromotionError, match="no \\[gate\\]"):
        await promote_gated(
            IndexRegistry(client), make_spec(gate=None), "x", golden=GOLDEN,
            golden_sha256="s", candidate=MemoryRetriever(), baseline=None,
        )  # fmt: skip


# --- CLI -------------------------------------------------------------------------------------


def test_cli_parser_surface() -> None:
    parse = cli.parser().parse_args
    assert parse(["diff", "finqa"]).base == "serving"
    build_args = parse(["build", "finqa", "--promote", "--base", "serving"])
    assert (build_args.promote, build_args.base) == (True, "serving")
    assert parse(["build", "finqa"]).base == ""
    assert parse(["gate", "finqa", "b1"]).build_id == "b1"
    assert parse(["rollback", "finqa", "--to", "b1"]).to == "b1"
    assert parse(["promote", "finqa", "b1", "--data-root", "x"]).build_id == "b1"


def write_spec(root: Path, gate: bool = True) -> Path:
    (root / "config" / "corpora").mkdir(parents=True)
    path = root / "config" / "corpora" / "filings.toml"
    path.write_text(
        'id = "filings"\ndescription = "x"\ntenant = "acme"\n'
        '[source]\nkind = "jsonl"\npath = "filings.jsonl"\n'
        f'[embedding]\nmodel = "{MODEL}"\nrevision = "{"a" * 40}"\ndimensions = {DIMS}\n'
        '[index]\nalias = "filings_idx"\n'
        + ('[gate]\ngolden = "golden.json"\nmin_recall = 0.5\n' if gate else "")
    )
    return path


def test_cli_gate_and_promote_errors_are_sanitized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_spec(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["gate", "filings", "b1", "--data-root", str(tmp_path)]) == 1
    assert "Golden set golden.json was not found" in capsys.readouterr().err
    write_spec_no_gate = tmp_path / "config" / "corpora" / "filings.toml"
    write_spec_no_gate.write_text(write_spec_no_gate.read_text().split("[gate]")[0])
    assert cli.main(["gate", "filings", "b1"]) == 1
    assert "defines no [gate]" in capsys.readouterr().err
