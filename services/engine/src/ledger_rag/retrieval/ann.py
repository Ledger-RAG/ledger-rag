"""Qdrant ANN strategy profiles, hybrid score fusion and diversity re-selection.

Opt-in and server-free: everything here is a pure function or a config builder over
``qdrant_client.models``, so it is unit-testable without a Qdrant server and changes
nothing in ``QdrantRetriever`` until a caller adopts it.

Profiles (``PROFILES``) pick the recall/latency/memory trade-off of the dense index:

* ``exact_small``: brute-force ``exact=True`` search for small tenants (recall 1.0).
* ``hnsw_balanced``: ``m=16``, ``ef_construct=128``, search ``hnsw_ef=96``.
* ``hnsw_high_recall``: ``m=32``, ``ef_construct=256``, search ``hnsw_ef=256``.
* ``scalar_int8_oversample``: INT8 scalar quantization held in RAM, full vectors on
  disk, oversampling plus dense rescoring against the original vectors.
* ``turbo4_oversample``: the same with 4-bit TurboQuant, half the RAM of INT8.
* ``binary_oversample_rescore``: 1-bit quantization (needs high dimensions), larger
  oversampling, rescoring against the original vectors.

Multi-tenancy follows Qdrant's payload partitioning: the ``tenant_id`` keyword index is
created with ``is_tenant=True`` and the HNSW config carries ``payload_m`` so each tenant
gets its own graph; ``disable_global_graph`` (``m=0``) is explicit because it makes any
unfiltered search degrade to a scan. Pre-retrieval filters stay owned by the retriever:
prefetch builders here refuse a filter that is not scoped to a tenant.

Fusion helpers (weighted RRF, convex combination over DBSF- or min-max-normalized
scores) and MMR operate on ``Hit`` lists and take an ``AccessContext``; any hit that
is not ``authorized()`` for the principal raises instead of being ranked, so these
helpers can only reorder and select evidence the caller was already allowed to see.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from qdrant_client import models

from ledger_rag.core.config import Quantization
from ledger_rag.core.models import Chunk, Hit, Principal, QueryRequest
from ledger_rag.retrieval.memory import authorized, tokenize

AnnStrategy = Literal[
    "exact_small",
    "hnsw_balanced",
    "hnsw_high_recall",
    "scalar_int8_oversample",
    "turbo4_oversample",
    "binary_oversample_rescore",
]
Normalization = Literal["dbsf", "minmax"]
Similarity = Callable[[Chunk, Chunk], float]
RRF_K = 60
MAX_CANDIDATE_POOL = 1000
MAX_MMR_CANDIDATES = 200
TENANT_FIELD = "tenant_id"


class AnnConfigError(ValueError):
    """An ANN profile, dimension or filter configuration that must not be used."""


class UnauthorizedHitError(RuntimeError):
    """A hit passed to a fusion or selection helper is not authorized for the principal."""


@dataclass(frozen=True)
class AnnProfile:
    strategy: AnnStrategy
    hnsw_m: int
    ef_construct: int
    # Search-time beam width; ``None`` for exact search, which ignores the graph.
    hnsw_ef: int | None
    payload_m: int | None
    exact: bool = False
    quantization: Quantization = "none"
    oversampling: float = 1.0
    rescore: bool = True
    quantile: float = 0.99
    full_scan_threshold_kb: int = 10_000
    on_disk_vectors: bool = False
    min_dimensions: int = 32

    def __post_init__(self) -> None:
        if self.hnsw_m < 0 or self.ef_construct < 4 or (self.hnsw_m and self.ef_construct < 16):
            raise AnnConfigError("Invalid HNSW graph parameters")
        if self.hnsw_ef is not None and self.hnsw_ef < 1:
            raise AnnConfigError("hnsw_ef must be positive")
        if self.payload_m is not None and self.payload_m < 1:
            raise AnnConfigError("payload_m must be positive")
        if not math.isfinite(self.oversampling) or not 1.0 <= self.oversampling <= 16.0:
            raise AnnConfigError("oversampling must be within [1, 16]")
        if not 0.5 <= self.quantile <= 1.0:
            raise AnnConfigError("quantile must be within [0.5, 1]")
        if self.quantization == "none" and self.oversampling != 1.0:
            raise AnnConfigError("Oversampling needs a quantized profile")
        if self.exact and self.quantization != "none":
            raise AnnConfigError("Exact search does not use quantization")


PROFILES: Mapping[AnnStrategy, AnnProfile] = {
    "exact_small": AnnProfile("exact_small", 16, 64, None, None, exact=True),
    "hnsw_balanced": AnnProfile("hnsw_balanced", 16, 128, 96, 16),
    "hnsw_high_recall": AnnProfile("hnsw_high_recall", 32, 256, 256, 32),
    "scalar_int8_oversample": AnnProfile(
        "scalar_int8_oversample",
        16,
        128,
        128,
        16,
        quantization="scalar",
        oversampling=2.0,
        on_disk_vectors=True,
    ),
    "turbo4_oversample": AnnProfile(
        "turbo4_oversample",
        16,
        128,
        128,
        16,
        quantization="turbo4",
        oversampling=2.0,
        on_disk_vectors=True,
    ),
    "binary_oversample_rescore": AnnProfile(
        "binary_oversample_rescore",
        16,
        128,
        128,
        16,
        quantization="binary",
        oversampling=4.0,
        on_disk_vectors=True,
        min_dimensions=1024,
    ),
}


def get_profile(strategy: AnnStrategy) -> AnnProfile:
    try:
        return PROFILES[strategy]
    except KeyError:
        raise AnnConfigError(f"Unknown ANN strategy {strategy!r}") from None


# --- Dimensions ---------------------------------------------------------------------


def validate_dimensions(
    profile: AnnProfile,
    dimensions: int,
    *,
    native_dimensions: int | None = None,
    matryoshka_dimensions: Sequence[int] | None = None,
    query_dimensions: int | None = None,
) -> None:
    """Fail closed on dimension mismatches; a truncated index is an explicit Matryoshka choice."""
    if dimensions < profile.min_dimensions:
        raise AnnConfigError(
            f"{profile.strategy} needs at least {profile.min_dimensions} dimensions"
        )
    if native_dimensions is not None and dimensions != native_dimensions:
        if dimensions > native_dimensions:
            raise AnnConfigError("Index dimensions exceed the embedding model's dimensions")
        if matryoshka_dimensions is None or dimensions not in matryoshka_dimensions:
            raise AnnConfigError("Truncated dimensions are not a supported Matryoshka prefix")
    if matryoshka_dimensions is not None and (
        any(size < 1 for size in matryoshka_dimensions)
        or (native_dimensions is not None and max(matryoshka_dimensions) > native_dimensions)
    ):
        raise AnnConfigError("Invalid Matryoshka dimension list")
    if query_dimensions is not None and query_dimensions != dimensions:
        raise AnnConfigError("Query vector dimensions differ from the index dimensions")


def truncate_matryoshka(vector: Sequence[float], dimensions: int) -> list[float]:
    """Prefix truncation re-normalized to unit length (Matryoshka representation)."""
    if not 1 <= dimensions <= len(vector) or any(not math.isfinite(x) for x in vector):
        raise AnnConfigError("Invalid Matryoshka truncation")
    head = [float(x) for x in vector[:dimensions]]
    norm = math.sqrt(sum(x * x for x in head))
    if norm == 0:
        raise AnnConfigError("Cannot normalize a zero vector")
    return [x / norm for x in head]


# --- Qdrant config builders ---------------------------------------------------------


def hnsw_config(
    profile: AnnProfile, *, tenant_partitioned: bool = True, disable_global_graph: bool = False
) -> models.HnswConfigDiff:
    if disable_global_graph and not (tenant_partitioned and profile.payload_m):
        raise AnnConfigError("Disabling the global graph needs tenant partitioning and payload_m")
    return models.HnswConfigDiff(
        m=0 if disable_global_graph else profile.hnsw_m,
        ef_construct=profile.ef_construct,
        full_scan_threshold=profile.full_scan_threshold_kb,
        payload_m=profile.payload_m if tenant_partitioned else None,
    )


_TURBO_BITS: Mapping[Quantization, models.TurboQuantBitSize] = {
    "turbo8": models.TurboQuantBitSize.BITS8,
    "turbo4": models.TurboQuantBitSize.BITS4,
    "turbo2": models.TurboQuantBitSize.BITS2,
    "turbo1": models.TurboQuantBitSize.BITS1,
}


def quantization_config(
    mode: Quantization, *, quantile: float = 0.99
) -> models.QuantizationConfig | None:
    """The Qdrant setting of a mode, with the compressed vectors held in RAM.

    TurboQuant needs Qdrant 1.18, its 8-bit form 1.20.
    """
    if mode == "scalar":
        return models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=quantile, always_ram=True
            )
        )
    if mode == "binary":
        return models.BinaryQuantization(binary=models.BinaryQuantizationConfig(always_ram=True))
    if mode in _TURBO_BITS:
        return models.TurboQuantization(
            turbo=models.TurboQuantQuantizationConfig(bits=_TURBO_BITS[mode], always_ram=True)
        )
    return None


def vector_params(
    profile: AnnProfile,
    dimensions: int,
    *,
    distance: models.Distance = models.Distance.COSINE,
    tenant_partitioned: bool = True,
    disable_global_graph: bool = False,
    native_dimensions: int | None = None,
    matryoshka_dimensions: Sequence[int] | None = None,
) -> models.VectorParams:
    validate_dimensions(
        profile,
        dimensions,
        native_dimensions=native_dimensions,
        matryoshka_dimensions=matryoshka_dimensions,
    )
    return models.VectorParams(
        size=dimensions,
        distance=distance,
        hnsw_config=hnsw_config(
            profile,
            tenant_partitioned=tenant_partitioned,
            disable_global_graph=disable_global_graph,
        ),
        quantization_config=quantization_config(profile.quantization, quantile=profile.quantile),
        on_disk=True if profile.on_disk_vectors else None,
    )


def tenant_index_schema() -> models.KeywordIndexParams:
    """Payload index schema for ``tenant_id``: co-locates and partitions a tenant's points."""
    return models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)


def search_params(profile: AnnProfile, *, rescore: bool | None = None) -> models.SearchParams:
    quantized = profile.quantization != "none"
    return models.SearchParams(
        hnsw_ef=profile.hnsw_ef,
        exact=profile.exact,
        quantization=models.QuantizationSearchParams(
            ignore=not quantized,
            rescore=profile.rescore if rescore is None else rescore,
            oversampling=profile.oversampling if quantized else None,
        ),
    )


def prefetch_limit(top_k: int, *, floor: int = 20, factor: int = 4) -> int:
    """Per-branch candidate pool handed to server-side fusion."""
    if top_k < 1:
        raise AnnConfigError("top_k must be positive")
    return min(MAX_CANDIDATE_POOL, max(top_k * factor, floor))


def assert_tenant_scoped(query_filter: models.Filter | None, tenant_id: str) -> None:
    """A prefetch must carry the principal's tenant condition in ``must``."""
    scoped = query_filter is not None and any(
        isinstance(condition, models.FieldCondition)
        and condition.key == TENANT_FIELD
        and isinstance(condition.match, models.MatchValue)
        and condition.match.value == tenant_id
        for condition in (query_filter.must if isinstance(query_filter.must, list) else [])
    )
    if not scoped:
        raise AnnConfigError("Prefetch filter must be scoped to the principal's tenant")


def dense_prefetch(
    vector: Sequence[float],
    *,
    query_filter: models.Filter,
    tenant_id: str,
    profile: AnnProfile,
    limit: int,
    using: str = "dense",
) -> models.Prefetch:
    assert_tenant_scoped(query_filter, tenant_id)
    return models.Prefetch(
        query=list(vector),
        using=using,
        filter=query_filter,
        limit=limit,
        params=search_params(profile),
    )


def sparse_prefetch(
    vector: models.SparseVector,
    *,
    query_filter: models.Filter,
    tenant_id: str,
    limit: int,
    using: str = "sparse",
) -> models.Prefetch:
    assert_tenant_scoped(query_filter, tenant_id)
    return models.Prefetch(query=vector, using=using, filter=query_filter, limit=limit)


def fusion_query(
    method: Literal["rrf", "dbsf"] = "rrf",
    *,
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> models.FusionQuery | models.RrfQuery:
    """Server-side fusion. Weights are per prefetch branch, in prefetch order."""
    if weights is not None:
        _check_weights(weights, len(weights))
    if method == "dbsf":
        if weights is not None and len(set(weights)) > 1:
            raise AnnConfigError("Server-side DBSF does not support weights")
        return models.FusionQuery(fusion=models.Fusion.DBSF)
    if k < 1:
        raise AnnConfigError("RRF k must be positive")
    # Always parameterized: the plain ``Fusion.RRF`` query would let the server pick its
    # own default (k=2) and diverge from the local ``weighted_rrf``.
    return models.RrfQuery(
        rrf=models.Rrf(k=k, weights=[float(w) for w in weights] if weights is not None else None)
    )


def ann_identity(
    profile: AnnProfile,
    dimensions: int,
    *,
    tenant_partitioned: bool = True,
    disable_global_graph: bool = False,
) -> dict[str, str | int | float]:
    """Collection-metadata identity of the *effective* index settings, for explicit migration
    checks: partitioning and the global graph change ``payload_m`` and ``m``, so they are
    stamped as built, not as the profile's nominal values."""
    effective = hnsw_config(
        profile, tenant_partitioned=tenant_partitioned, disable_global_graph=disable_global_graph
    )
    return {
        "ledger_ann_strategy": profile.strategy,
        "ledger_ann_m": effective.m or 0,
        "ledger_ann_ef_construct": profile.ef_construct,
        "ledger_ann_payload_m": effective.payload_m or 0,
        "ledger_ann_quantization": profile.quantization,
        "ledger_ann_dimensions": dimensions,
    }


def is_ann_metadata(metadata: Mapping[str, object] | None) -> bool:
    """True for a collection provisioned with an ANN profile (legacy mode must refuse it)."""
    return any(key.startswith("ledger_ann_") for key in metadata or {})


def diff_vector_params(expected: models.VectorParams, actual: models.VectorParams) -> list[str]:
    """Names of the settings that differ; never alters the collection (readiness is read-only)."""
    problems: list[str] = []
    if expected.size != actual.size:
        problems.append("size")
    if expected.distance != actual.distance:
        problems.append("distance")
    want, have = expected.hnsw_config, actual.hnsw_config
    if want is not None:
        for name in ("m", "ef_construct"):
            if getattr(want, name) is not None and getattr(want, name) != getattr(have, name, None):
                problems.append(f"hnsw_{name}")
        # Unset and 0 both mean "no payload graph"; compare both directions.
        if (want.payload_m or 0) != (getattr(have, "payload_m", None) or 0):
            problems.append("hnsw_payload_m")
    if expected.quantization_config != actual.quantization_config:
        problems.append("quantization")
    return problems


# --- Fusion -------------------------------------------------------------------------


@dataclass(frozen=True)
class AccessContext:
    """The authenticated principal and request every fused or selected hit must satisfy."""

    principal: Principal
    query: QueryRequest


def _check_weights(weights: Sequence[float], expected: int) -> list[float]:
    if (
        len(weights) != expected
        or not expected
        or any(not math.isfinite(w) or w < 0 for w in weights)
        or sum(weights) <= 0
    ):
        raise AnnConfigError("Fusion weights must be finite, non-negative and match the rankings")
    return [float(w) for w in weights]


def _prepare(
    rankings: Sequence[Sequence[Hit]], weights: Sequence[float] | None, access: AccessContext
) -> tuple[list[dict[str, Hit]], list[float]]:
    """Per-ranking best-first dedup by chunk id, after the ACL re-check."""
    resolved = _check_weights(
        weights if weights is not None else [1.0] * len(rankings), len(rankings)
    )
    prepared: list[dict[str, Hit]] = []
    for ranking in rankings:
        unique: dict[str, Hit] = {}
        for hit in ranking:
            _require_authorized(hit, access)
            if not math.isfinite(hit.score):
                raise AnnConfigError("Hit scores must be finite")
            unique.setdefault(hit.chunk.id, hit)
        prepared.append(unique)
    return prepared, resolved


def _require_authorized(hit: Hit, access: AccessContext) -> None:
    if not authorized(hit.chunk, access.principal, access.query):
        raise UnauthorizedHitError("Hit is not authorized for this principal")


def _ranked(scores: Mapping[str, float], hits: Mapping[str, Hit], top_k: int) -> list[Hit]:
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [Hit(chunk=hits[key].chunk, score=scores[key]) for key in order[:top_k]]


def weighted_rrf(
    rankings: Sequence[Sequence[Hit]],
    *,
    access: AccessContext,
    top_k: int,
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> list[Hit]:
    """Qdrant's weighted RRF over best-first rankings; deterministic tie-break by id.

    Each ranking adds ``1 / (rank / w + k - 1)`` for a 1-based ``rank`` (Qdrant's
    ``1 / ((pos + 1) / w + k - 1)``), so ``k`` and the weights mean on the server and
    locally exactly the same thing; a weight of 0 contributes nothing.
    """
    if top_k < 1 or k < 1:
        raise AnnConfigError("top_k and k must be positive")
    prepared, resolved = _prepare(rankings, weights, access)
    scores: dict[str, float] = {}
    hits: dict[str, Hit] = {}
    for ranking, weight in zip(prepared, resolved, strict=True):
        for rank, (key, hit) in enumerate(ranking.items(), 1):
            gain = 1.0 / (rank / weight + k - 1) if weight > 0 else 0.0
            scores[key] = scores.get(key, 0.0) + gain
            hits.setdefault(key, hit)
    return _ranked(scores, hits, top_k)


def dbsf_normalize(scores: Sequence[float]) -> list[float]:
    """Distribution-based score fusion scaling: ``mean +/- 3 sigma`` mapped to [0, 1].

    Scores outside the band are clipped. A constant list carries no ranking signal and
    maps to 0.5 so it neither boosts nor suppresses its candidates.
    """
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    sigma = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
    if sigma == 0:
        return [0.5] * len(scores)
    low, span = mean - 3 * sigma, 6 * sigma
    return [min(1.0, max(0.0, (s - low) / span)) for s in scores]


def minmax_normalize(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high == low:
        return [0.5] * len(scores)
    return [(s - low) / (high - low) for s in scores]


def convex_fusion(
    rankings: Sequence[Sequence[Hit]],
    *,
    access: AccessContext,
    top_k: int,
    weights: Sequence[float] | None = None,
    normalization: Normalization = "dbsf",
) -> list[Hit]:
    """Convex combination of per-ranking normalized scores; absent candidates contribute 0."""
    if top_k < 1:
        raise AnnConfigError("top_k must be positive")
    prepared, resolved = _prepare(rankings, weights, access)
    total = sum(resolved)
    normalize = dbsf_normalize if normalization == "dbsf" else minmax_normalize
    scores: dict[str, float] = {}
    hits: dict[str, Hit] = {}
    for ranking, weight in zip(prepared, resolved, strict=True):
        keys = list(ranking)
        for key, value in zip(keys, normalize([ranking[key].score for key in keys]), strict=True):
            scores[key] = scores.get(key, 0.0) + weight / total * value
            hits.setdefault(key, ranking[key])
    return _ranked(scores, hits, top_k)


# --- Diversity ----------------------------------------------------------------------


def _shingles(chunk: Chunk) -> frozenset[tuple[str, ...]]:
    words = tokenize(chunk.text)
    if len(words) < 3:
        return frozenset({tuple(words)}) if words else frozenset()
    return frozenset(tuple(words[i : i + 3]) for i in range(len(words) - 2))


def lexical_similarity(a: Chunk, b: Chunk) -> float:
    """Word-trigram Jaccard, or containment (scaled 0.9) when one chunk sits inside the other."""
    return _shingle_similarity(_shingles(a), _shingles(b))


def _shingle_similarity(
    left: frozenset[tuple[str, ...]], right: frozenset[tuple[str, ...]]
) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    jaccard = overlap / len(left | right)
    if min(len(left), len(right)) >= 5:
        return max(jaccard, 0.9 * overlap / min(len(left), len(right)))
    return jaccard


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise AnnConfigError("Vectors must have equal, non-zero length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0 or not math.isfinite(dot):
        raise AnnConfigError("Cannot compare zero or non-finite vectors")
    return dot / norm


def embedding_similarity(vectors: Mapping[str, Sequence[float]]) -> Similarity:
    """Similarity from stored chunk vectors keyed by chunk id; a missing vector is an error."""

    def similarity(a: Chunk, b: Chunk) -> float:
        try:
            return cosine_similarity(vectors[a.id], vectors[b.id])
        except KeyError:
            raise AnnConfigError("Missing vector for a candidate chunk") from None

    return similarity


def mmr_select(
    hits: Sequence[Hit],
    *,
    access: AccessContext,
    top_k: int,
    diversity: float = 0.3,
    duplicate_threshold: float = 0.9,
    similarity: Similarity = lexical_similarity,
) -> list[Hit]:
    """Maximal Marginal Relevance with a hard near-duplicate cutoff.

    ``diversity`` in [0, 1] is ``1 - lambda``: 0 keeps the input ranking, higher values
    trade relevance for novelty. A candidate whose similarity to an already selected
    chunk reaches ``duplicate_threshold`` is dropped outright, which removes overlapping
    windows and repeated table fragments of the same filing page. Relevance is min-max
    normalized scores; ties resolve by chunk id.
    """
    if top_k < 1 or not 0.0 <= diversity <= 1.0 or not 0.0 < duplicate_threshold <= 1.0:
        raise AnnConfigError("Invalid MMR parameters")
    if len(hits) > MAX_MMR_CANDIDATES:
        raise AnnConfigError(f"MMR accepts at most {MAX_MMR_CANDIDATES} candidates")
    prepared, _ = _prepare([hits], None, access)
    candidates = list(prepared[0].values())
    if not candidates:
        return []
    if similarity is lexical_similarity:
        # Tokenize each candidate once instead of on every pairwise comparison.
        shingles = {hit.chunk.id: _shingles(hit.chunk) for hit in candidates}

        def similarity(a: Chunk, b: Chunk) -> float:
            return _shingle_similarity(shingles[a.id], shingles[b.id])

    low = min(hit.score for hit in candidates)
    high = max(hit.score for hit in candidates)
    relevance = {
        hit.chunk.id: 1.0 if high == low else (hit.score - low) / (high - low) for hit in candidates
    }
    selected: list[Hit] = []
    pool = sorted(candidates, key=lambda hit: (-hit.score, hit.chunk.id))
    while pool and len(selected) < top_k:
        best: tuple[float, str] | None = None
        survivors: list[Hit] = []
        chosen: Hit | None = None
        for hit in pool:
            redundancy = max(
                (similarity(hit.chunk, picked.chunk) for picked in selected), default=0.0
            )
            if redundancy >= duplicate_threshold:
                continue
            survivors.append(hit)
            value = (1 - diversity) * relevance[hit.chunk.id] - diversity * redundancy
            key = (-value, hit.chunk.id)
            if best is None or key < best:
                best, chosen = key, hit
        if chosen is None:
            break
        selected.append(chosen)
        pool = [hit for hit in survivors if hit.chunk.id != chosen.chunk.id]
    return selected
