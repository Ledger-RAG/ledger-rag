import math
from datetime import date

import pytest
from qdrant_client import models

from ledger_rag.core.models import Chunk, Hit, Principal, QueryRequest
from ledger_rag.retrieval.ann import (
    PROFILES,
    RRF_K,
    AccessContext,
    AnnConfigError,
    AnnProfile,
    UnauthorizedHitError,
    ann_identity,
    convex_fusion,
    cosine_similarity,
    dbsf_normalize,
    dense_prefetch,
    diff_vector_params,
    embedding_similarity,
    fusion_query,
    get_profile,
    hnsw_config,
    lexical_similarity,
    minmax_normalize,
    mmr_select,
    prefetch_limit,
    search_params,
    select_profile,
    tenant_index_schema,
    truncate_matryoshka,
    validate_dimensions,
    vector_params,
    weighted_rrf,
)
from ledger_rag.retrieval.qdrant import QdrantRetriever


def chunk(ident: str, text: str = "", **update: object) -> Chunk:
    base = Chunk(
        id=ident,
        document_id="doc",
        tenant_id="demo",
        title="t",
        text=text or f"unique text for {ident} " + ident * 5,
        parent_text="",
        source="s",
        published_at=date(2025, 1, 1),
        ordinal=0,
        content_hash=ident,
    )
    return base.model_copy(update=update)


def hit(ident: str, score: float, text: str = "", **update: object) -> Hit:
    return Hit(chunk=chunk(ident, text, **update), score=score)


@pytest.fixture
def access() -> AccessContext:
    return AccessContext(
        Principal(subject="u", tenant_id="demo", groups=["a"]),
        QueryRequest(question="q", as_of=date(2025, 6, 1)),
    )


# --- Profiles and Qdrant config ----------------------------------------------------


def test_all_five_profiles_exist_with_expected_hnsw_values() -> None:
    assert set(PROFILES) == {
        "exact_small",
        "hnsw_balanced",
        "hnsw_high_recall",
        "scalar_int8_oversample",
        "binary_oversample_rescore",
    }
    balanced, high = PROFILES["hnsw_balanced"], PROFILES["hnsw_high_recall"]
    assert (balanced.hnsw_m, balanced.ef_construct, balanced.hnsw_ef) == (16, 128, 96)
    assert (high.hnsw_m, high.ef_construct, high.hnsw_ef) == (32, 256, 256)
    assert search_params(PROFILES["exact_small"]).exact is True
    with pytest.raises(AnnConfigError):
        get_profile("nope")  # type: ignore[arg-type]


def test_hnsw_config_partitions_by_tenant() -> None:
    config = hnsw_config(PROFILES["hnsw_balanced"])
    assert (config.m, config.ef_construct, config.payload_m) == (16, 128, 16)
    plain = hnsw_config(PROFILES["hnsw_balanced"], tenant_partitioned=False)
    assert plain.payload_m is None
    only_tenant = hnsw_config(PROFILES["hnsw_balanced"], disable_global_graph=True)
    assert only_tenant.m == 0 and only_tenant.payload_m == 16
    with pytest.raises(AnnConfigError):
        hnsw_config(PROFILES["hnsw_balanced"], tenant_partitioned=False, disable_global_graph=True)


def test_tenant_index_uses_is_tenant() -> None:
    schema = tenant_index_schema()
    assert schema.is_tenant is True and schema.type == models.KeywordIndexType.KEYWORD


def test_quantized_profiles_build_vector_params_and_search_params() -> None:
    scalar = vector_params(PROFILES["scalar_int8_oversample"], 1536)
    assert isinstance(scalar.quantization_config, models.ScalarQuantization)
    assert scalar.quantization_config.scalar.type == models.ScalarType.INT8
    assert scalar.on_disk is True
    params = search_params(PROFILES["scalar_int8_oversample"])
    assert params.quantization is not None
    assert (params.quantization.ignore, params.quantization.rescore) == (False, True)
    assert params.quantization.oversampling == 2.0
    binary = vector_params(PROFILES["binary_oversample_rescore"], 1536)
    assert isinstance(binary.quantization_config, models.BinaryQuantization)
    assert search_params(PROFILES["binary_oversample_rescore"]).quantization.oversampling == 4.0  # type: ignore[union-attr]
    flat = search_params(PROFILES["hnsw_balanced"])
    assert flat.hnsw_ef == 96 and flat.quantization.ignore is True  # type: ignore[union-attr]


def test_profile_validation() -> None:
    with pytest.raises(AnnConfigError):
        AnnProfile("hnsw_balanced", 16, 128, 0, 16)
    with pytest.raises(AnnConfigError):
        AnnProfile("hnsw_balanced", 16, 128, 96, 16, oversampling=2.0)
    with pytest.raises(AnnConfigError):
        AnnProfile("hnsw_balanced", 16, 8, 96, 16)
    with pytest.raises(AnnConfigError):
        AnnProfile(
            "scalar_int8_oversample", 16, 128, 96, 16, quantization="scalar", oversampling=99
        )


def test_select_profile_is_deterministic() -> None:
    assert select_profile(1_000, 1536).strategy == "exact_small"
    assert select_profile(1_000_000, 1536).strategy == "hnsw_balanced"
    assert select_profile(1_000_000, 1536, high_recall=True).strategy == "hnsw_high_recall"
    assert (
        select_profile(1_000_000, 1536, memory_constrained=True).strategy
        == "binary_oversample_rescore"
    )
    assert (
        select_profile(1_000_000, 512, memory_constrained=True).strategy == "scalar_int8_oversample"
    )


def test_dimension_validation_and_matryoshka() -> None:
    binary = PROFILES["binary_oversample_rescore"]
    with pytest.raises(AnnConfigError, match="at least 1024"):
        validate_dimensions(binary, 512)
    validate_dimensions(
        PROFILES["hnsw_balanced"],
        512,
        native_dimensions=1536,
        matryoshka_dimensions=[256, 512, 1536],
    )
    with pytest.raises(AnnConfigError, match="Matryoshka"):
        validate_dimensions(
            PROFILES["hnsw_balanced"], 768, native_dimensions=1536, matryoshka_dimensions=[256, 512]
        )
    with pytest.raises(AnnConfigError, match="Matryoshka"):
        validate_dimensions(PROFILES["hnsw_balanced"], 512, native_dimensions=1536)
    with pytest.raises(AnnConfigError, match="exceed"):
        validate_dimensions(PROFILES["hnsw_balanced"], 2048, native_dimensions=1536)
    with pytest.raises(AnnConfigError, match="Query"):
        validate_dimensions(PROFILES["hnsw_balanced"], 1536, query_dimensions=1024)
    vector = truncate_matryoshka([3.0, 4.0, 12.0], 2)
    assert vector == pytest.approx([0.6, 0.8])
    with pytest.raises(AnnConfigError):
        truncate_matryoshka([1.0, 2.0], 3)
    with pytest.raises(AnnConfigError):
        truncate_matryoshka([0.0, 0.0, 1.0], 2)


def test_prefetch_requires_tenant_scoped_filter() -> None:
    profile = PROFILES["hnsw_balanced"]
    scoped = QdrantRetriever._filter(
        QueryRequest(question="q"), Principal(subject="u", tenant_id="demo")
    )
    prefetch = dense_prefetch(
        [0.1, 0.2], query_filter=scoped, tenant_id="demo", profile=profile, limit=20
    )
    assert prefetch.limit == 20 and prefetch.filter is scoped and prefetch.using == "dense"
    for bad in (models.Filter(must=[]), models.Filter(should=[])):
        with pytest.raises(AnnConfigError, match="tenant"):
            dense_prefetch([0.1], query_filter=bad, tenant_id="demo", profile=profile, limit=5)
    with pytest.raises(AnnConfigError, match="tenant"):
        dense_prefetch([0.1], query_filter=scoped, tenant_id="other", profile=profile, limit=5)


def test_fusion_query_and_prefetch_limit() -> None:
    default = fusion_query("rrf")
    assert isinstance(default, models.RrfQuery)  # never the server-default k=2 form
    assert default.rrf.k == 60 and default.rrf.weights is None
    weighted = fusion_query("rrf", weights=[2.0, 1.0], k=30)
    assert isinstance(weighted, models.RrfQuery)
    assert weighted.rrf.weights == [2.0, 1.0] and weighted.rrf.k == 30
    assert fusion_query("dbsf").fusion == models.Fusion.DBSF  # type: ignore[union-attr]
    with pytest.raises(AnnConfigError):
        fusion_query("dbsf", weights=[2.0, 1.0])
    with pytest.raises(AnnConfigError):
        fusion_query("rrf", weights=[-1.0, 1.0])
    assert prefetch_limit(5) == 20 and prefetch_limit(10) == 40 and prefetch_limit(900) == 1000


def test_identity_and_drift_diff() -> None:
    profile = PROFILES["scalar_int8_oversample"]
    identity = ann_identity(profile, 1536)
    assert identity["ledger_ann_quantization"] == "scalar"
    expected = vector_params(profile, 1536)
    assert diff_vector_params(expected, expected) == []
    other = vector_params(PROFILES["hnsw_high_recall"], 1024)
    assert set(diff_vector_params(expected, other)) == {
        "size",
        "hnsw_m",
        "hnsw_ef_construct",
        "hnsw_payload_m",
        "quantization",
    }


# --- Fusion --------------------------------------------------------------------------


def test_weighted_rrf_matches_hand_computation_and_weights(access: AccessContext) -> None:
    dense = [hit("a", 0.9), hit("b", 0.8), hit("c", 0.1)]
    sparse = [hit("b", 9.0), hit("c", 5.0), hit("d", 1.0)]
    fused = weighted_rrf([dense, sparse], access=access, top_k=4)
    expected_b = 1 / 61 + 1 / 60
    scores = {h.chunk.id: h.score for h in fused}
    assert scores["b"] == pytest.approx(expected_b)
    assert [h.chunk.id for h in fused] == ["b", "c", "a", "d"]
    heavy = weighted_rrf([dense, sparse], access=access, top_k=1, weights=[1.0, 10.0])
    assert heavy[0].chunk.id == "b"
    dense_only = weighted_rrf([dense, sparse], access=access, top_k=1, weights=[1.0, 0.0])
    assert dense_only[0].chunk.id == "a"
    assert fused == weighted_rrf([dense, sparse], access=access, top_k=4)


def test_rrf_dedups_within_a_ranking_and_breaks_ties_by_id(access: AccessContext) -> None:
    fused = weighted_rrf([[hit("b", 1), hit("b", 0.5)], [hit("a", 1)]], access=access, top_k=5)
    assert [h.chunk.id for h in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1 / 60)


def test_fusion_rejects_unauthorized_hits_and_bad_weights(access: AccessContext) -> None:
    cases = [
        hit("x", 1, tenant_id="rival"),
        hit("x", 1, allowed_groups=["finance"]),
        hit("x", 1, published_at=date(2026, 1, 1)),
    ]
    for bad in cases:
        rankings = [[hit("a", 1)], [bad]]
        with pytest.raises(UnauthorizedHitError):
            weighted_rrf(rankings, access=access, top_k=2)
        with pytest.raises(UnauthorizedHitError):
            convex_fusion(rankings, access=access, top_k=2)
        with pytest.raises(UnauthorizedHitError):
            mmr_select([hit("a", 1), bad], access=access, top_k=2)
    for weights in ([1.0], [0.0, 0.0], [float("nan"), 1.0], [-1.0, 2.0]):
        with pytest.raises(AnnConfigError):
            weighted_rrf([[hit("a", 1)], [hit("b", 1)]], access=access, top_k=1, weights=weights)
    with pytest.raises(AnnConfigError):
        weighted_rrf([[hit("a", float("nan"))]], access=access, top_k=1)
    # Authorized group chunks pass.
    ok = hit("g", 1, allowed_groups=["a"])
    assert weighted_rrf([[ok]], access=access, top_k=1)[0].chunk.id == "g"


def test_normalizers() -> None:
    assert dbsf_normalize([]) == []
    assert dbsf_normalize([2.0, 2.0]) == [0.5, 0.5]
    values = dbsf_normalize([0.0, 1.0, 2.0])
    assert values[1] == pytest.approx(0.5)
    assert values[0] < values[1] < values[2]
    assert all(0.0 <= v <= 1.0 for v in dbsf_normalize([0, 0, 0, 0, 100]))
    assert minmax_normalize([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]
    assert minmax_normalize([5.0]) == [0.5]
    mean = 1.0
    sigma = math.sqrt(2 / 3)
    assert dbsf_normalize([0.0, 1.0, 2.0])[0] == pytest.approx(
        (0.0 - (mean - 3 * sigma)) / (6 * sigma)
    )


def test_convex_fusion_is_scale_invariant_and_weighted(access: AccessContext) -> None:
    dense = [hit("a", 0.9), hit("b", 0.5), hit("c", 0.1)]
    # BM25-like scores live on a different scale; normalization makes them comparable.
    sparse = [hit("c", 30.0), hit("b", 10.0), hit("a", 1.0)]
    dense_heavy = convex_fusion([dense, sparse], access=access, top_k=3, weights=[4.0, 1.0])
    sparse_heavy = convex_fusion([dense, sparse], access=access, top_k=3, weights=[1.0, 4.0])
    assert dense_heavy[0].chunk.id == "a" and sparse_heavy[0].chunk.id == "c"
    scaled = [hit(h.chunk.id, h.score * 1000) for h in sparse]
    assert [h.chunk.id for h in convex_fusion([dense, scaled], access=access, top_k=3)] == [
        h.chunk.id for h in convex_fusion([dense, sparse], access=access, top_k=3)
    ]
    mm = convex_fusion([dense, sparse], access=access, top_k=3, normalization="minmax")
    assert {h.chunk.id for h in mm} == {"a", "b", "c"}
    assert all(0.0 <= h.score <= 1.0 + 1e-9 for h in dense_heavy)


# --- MMR -----------------------------------------------------------------------------

PAGE = "revenue grew twelve percent in the cloud segment during fiscal year driven by demand"


def test_mmr_drops_near_duplicates_from_same_page(access: AccessContext) -> None:
    hits = [
        hit("dup1", 0.95, PAGE),
        hit("dup2", 0.94, PAGE + " today"),
        hit(
            "other",
            0.60,
            "total debt maturities extend through fiscal 2031 under the credit facility",
        ),
        hit("dup3", 0.93, PAGE),
    ]
    picked = mmr_select(hits, access=access, top_k=3)
    assert [h.chunk.id for h in picked] == ["dup1", "other"]


def test_mmr_diversity_zero_preserves_ranking_and_high_diversity_reorders(
    access: AccessContext,
) -> None:
    near = "operating margin improved on lower cost of sales and favorable mix this year"
    hits = [
        hit("a", 1.0, near),
        hit("b", 0.9, near.replace("favorable", "better") + " overall"),
        hit("c", 0.8, "capital expenditures were funded from operating cash flow in the period"),
    ]
    same = mmr_select(hits, access=access, top_k=3, diversity=0.0, duplicate_threshold=1.0)
    assert [h.chunk.id for h in same] == ["a", "b", "c"]
    diverse = mmr_select(hits, access=access, top_k=3, diversity=0.9, duplicate_threshold=1.0)
    assert [h.chunk.id for h in diverse][:2] == ["a", "c"]


def test_mmr_bounds_and_embedding_similarity(access: AccessContext) -> None:
    assert mmr_select([], access=access, top_k=3) == []
    with pytest.raises(AnnConfigError):
        mmr_select([hit("a", 1)], access=access, top_k=0)
    with pytest.raises(AnnConfigError):
        mmr_select([hit("a", 1)], access=access, top_k=1, diversity=1.5)
    vectors = {"a": [1.0, 0.0], "b": [0.99, 0.01], "c": [0.0, 1.0]}
    hits = [hit("a", 1.0), hit("b", 0.9), hit("c", 0.5)]
    picked = mmr_select(
        hits,
        access=access,
        top_k=2,
        similarity=embedding_similarity(vectors),
        duplicate_threshold=0.95,
    )
    assert [h.chunk.id for h in picked] == ["a", "c"]
    with pytest.raises(AnnConfigError):
        mmr_select(hits, access=access, top_k=2, similarity=embedding_similarity({"a": [1.0, 0.0]}))
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert lexical_similarity(chunk("x", PAGE), chunk("y", PAGE)) == 1.0
    assert (
        lexical_similarity(chunk("x", "alpha beta gamma delta"), chunk("y", "one two three four"))
        == 0.0
    )


def test_mmr_is_deterministic(access: AccessContext) -> None:
    hits = [hit(name, 1.0, f"distinct {name} words about topic {name} here") for name in "dcba"]
    first = mmr_select(hits, access=access, top_k=4)
    assert first == mmr_select(list(reversed(hits)), access=access, top_k=4)


def test_explicit_rrf_k_reaches_qdrant_and_mmr_input_is_bounded(access: AccessContext) -> None:
    query = fusion_query("rrf", k=10)
    assert isinstance(query, models.RrfQuery) and query.rrf.k == 10
    many = [hit(f"c{i:04d}", 1.0 - i / 1000) for i in range(201)]
    with pytest.raises(AnnConfigError, match="at most"):
        mmr_select(many, access=access, top_k=3)


def _scored(ranking: list[Hit], ids: dict[str, int]) -> list[models.ScoredPoint]:
    return [
        models.ScoredPoint(id=ids[h.chunk.id], version=0, score=h.score, payload=None, vector=None)
        for h in ranking
    ]


@pytest.mark.parametrize(
    ("weights", "k"),
    [
        (None, 60),
        (None, 2),
        (None, 10),
        ([2.0, 1.0], 60),
        ([0.5, 3.0, 1.0], 30),
        ([1.0, 0.0, 1.0], 60),
        ([1.0, 1.0, 1.0], 1),
    ],
)
def test_weighted_rrf_matches_qdrant_client_fusion(
    access: AccessContext, weights: list[float] | None, k: int
) -> None:
    from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

    names = ["a", "b", "c", "d", "e"]
    ids = {name: number for number, name in enumerate(names, 1)}
    rankings = [
        [hit("a", 3), hit("b", 2), hit("c", 1)],
        [hit("c", 9), hit("a", 8), hit("d", 7)],
        [hit("e", 1), hit("b", 0.5)],
    ]
    if weights is not None:
        rankings = rankings[: len(weights)]
    expected = reciprocal_rank_fusion(
        [_scored(r, ids) for r in rankings], limit=10, ranking_constant_k=k, weights=weights
    )
    ours = weighted_rrf(rankings, access=access, top_k=10, weights=weights, k=k)
    by_id = {number: name for name, number in ids.items()}
    assert {h.chunk.id: h.score for h in ours} == pytest.approx(
        {by_id[int(p.id)]: p.score for p in expected}
    )


def test_weighted_rrf_tie_order_is_deterministic_and_scores_match_server(
    access: AccessContext,
) -> None:
    from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

    ids = {"x": 1, "y": 2}
    rankings = [[hit("y", 1)], [hit("x", 1)]]  # both are rank 1 in one list: an exact tie
    ours = weighted_rrf(rankings, access=access, top_k=2)
    assert [h.chunk.id for h in ours] == ["x", "y"]  # ties break by chunk id
    server = reciprocal_rank_fusion(
        [_scored(r, ids) for r in rankings], limit=2, ranking_constant_k=RRF_K
    )
    assert {p.id: p.score for p in server} == pytest.approx({1: ours[0].score, 2: ours[1].score})


def test_fusion_query_carries_the_same_parameters_as_the_local_fusion() -> None:
    query = fusion_query("rrf", weights=[2.0, 1.0])
    assert isinstance(query, models.RrfQuery)
    assert query.rrf.k == RRF_K and query.rrf.weights == [2.0, 1.0]


def test_identity_stamps_effective_partitioning_and_drift_is_symmetric() -> None:
    profile = PROFILES["hnsw_balanced"]
    partitioned = ann_identity(profile, 1536)
    flat = ann_identity(profile, 1536, tenant_partitioned=False)
    assert partitioned["ledger_ann_payload_m"] and flat["ledger_ann_payload_m"] == 0
    with_graph = vector_params(profile, 1536)
    without = vector_params(profile, 1536, tenant_partitioned=False)
    # Unset and set payload_m drift is caught in both directions.
    assert "hnsw_payload_m" in diff_vector_params(without, with_graph)
    assert "hnsw_payload_m" in diff_vector_params(with_graph, without)
