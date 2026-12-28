import json
import logging
import os
import re
from collections.abc import Iterable
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Request fields owned by the provider or by typed settings; extra_body may not override them.
LLM_RESERVED_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "stream_options",
        "n",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "seed",
        "reasoning_effort",
    }
)


def validate_service_url(endpoint: str, *, https: bool = False) -> None:
    """Reject non-HTTP(S) URLs and URLs carrying credentials, queries or fragments."""
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Service endpoints must be HTTP URLs without embedded credentials")
    if https and parsed.scheme != "https":
        raise ValueError("Production service endpoints must use HTTPS")


# Compression of the searched copy of the dense vectors; the originals stay on disk for
# rescoring. The digit of a TurboQuant mode is its bits per dimension (float32 has 32).
Quantization = Literal["none", "scalar", "binary", "turbo8", "turbo4", "turbo2", "turbo1"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LEDGER_",
        env_file=None,
        secrets_dir=None,
        extra="ignore",
        hide_input_in_errors=True,
    )
    environment: Literal["development", "production"] = "development"
    auth_mode: Literal["demo", "oidc"] = "demo"
    demo_token: SecretStr | None = None
    oidc_issuer: str = ""
    oidc_audience: str = ""
    oidc_jwks_url: str = ""
    # Where the identity provider puts tenant, roles and groups: an exact claim name (also
    # URL-shaped ones) or a dotted path such as ``realm_access.roles`` (Keycloak).
    oidc_tenant_claim: str = Field(default="tenant_id", min_length=1, max_length=256)
    oidc_roles_claim: str = Field(default="roles", min_length=1, max_length=256)
    oidc_groups_claim: str = Field(default="groups", min_length=1, max_length=256)
    # Single-tenant installs: tenant for tokens that carry no tenant claim. Empty rejects them.
    oidc_default_tenant: str = Field(default="", max_length=200)
    # Identity of the development-only demo token.
    demo_tenant: str = Field(default="demo", min_length=1, max_length=200)
    demo_groups: list[str] = Field(default_factory=lambda: ["analyst"], max_length=100)
    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    # No default endpoint: prompts and documents only go where the operator points them.
    llm_base_url: str = ""
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = Field(default=20, gt=0, le=120)
    # ``prompted`` describes tools in text for servers without a tool-call parser; ``off``
    # sends none. Never switched automatically: the provider error names this setting.
    llm_tool_mode: Literal["native", "prompted", "off"] = "native"
    # Optional failover provider (generation.router): used only for quota, circuit-open
    # and retryable upstream failures of the primary, never for auth or bad requests.
    llm_fallback_provider: Literal["", "openai", "anthropic"] = ""
    llm_fallback_base_url: str = ""
    llm_fallback_api_key: SecretStr | None = None
    llm_fallback_model: str = ""
    llm_fallback_tool_mode: Literal["native", "prompted", "off"] = "native"
    llm_fallback_extra_body: dict[str, Any] = Field(default_factory=dict)
    # Local sliding-window quotas per provider; 0 means unlimited for that dimension.
    llm_primary_rpm: int = Field(default=0, ge=0, le=1_000_000)
    llm_primary_tpm: int = Field(default=0, ge=0, le=1_000_000_000)
    llm_primary_rpd: int = Field(default=0, ge=0, le=100_000_000)
    llm_fallback_rpm: int = Field(default=0, ge=0, le=1_000_000)
    llm_fallback_tpm: int = Field(default=0, ge=0, le=1_000_000_000)
    llm_fallback_rpd: int = Field(default=0, ge=0, le=100_000_000)
    llm_breaker_failures: int = Field(default=5, ge=1, le=100)
    llm_breaker_reset_seconds: float = Field(default=30, gt=0, le=3600)
    embedding_base_url: str = ""
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=32, le=8192)
    embedding_space_id: str = Field(default="", max_length=256, pattern=r"^[a-zA-Z0-9._:/@+-]*$")
    # Instruction prefix some embedding models expect on queries only (e.g. BGE, E5, Arctic).
    embedding_query_prefix: str = Field(default="", max_length=200)
    retrieval_fusion: Literal["hybrid", "dense", "sparse"] = "hybrid"
    # Chunk profile the Qdrant collection was built with; checked against its metadata.
    chunk_profile: Literal["v1", "v2", "v3"] = "v1"
    # Summary cache version (``<prompt>/<model>``) a v3 collection was built from.
    chunk_summary_version: str = Field(default="", max_length=128, pattern=r"^[a-zA-Z0-9._:/@+-]*$")
    embedding_batch_size: int = Field(default=32, ge=1, le=2048)
    # Batches of one document upload that are embedded at the same time.
    embedding_concurrency: int = Field(default=4, ge=1, le=64)
    qdrant_quantization: Quantization = "none"
    qdrant_oversampling: float = Field(default=2.0, ge=1.0, le=16.0)
    # How many graph candidates a dense search visits: more finds more of the true nearest
    # passages and takes longer. Strategies other than "legacy" bring their own.
    qdrant_hnsw_ef: int = Field(default=128, ge=16, le=4096)
    reranker_url: str = ""
    # Optional voice-profile endpoint for VllmRerankingRetriever; receives the same key.
    reranker_voice_url: str = ""
    reranker_api_key: SecretStr | None = None
    reranker_timeout_seconds: float = Field(default=3, gt=0, le=60)
    rerank_candidates: int = Field(default=20, ge=1, le=100)
    retrieval_backend: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "ledger_chunks"
    qdrant_upsert_batch_size: int = Field(default=128, ge=1, le=2048)
    seed_path: Path | None = None
    rate_limit_per_minute: int = Field(default=60, ge=1)
    max_concurrent_queries: int = Field(default=32, ge=1, le=1000)
    query_deadline_seconds: float = Field(default=25, gt=0, le=180)
    # Embedding plus index write of one POST /v1/documents batch; far slower than a query.
    ingest_deadline_seconds: float = Field(default=600, gt=0, le=3600)
    # Slots reserved for the phone service (profile=voice and the ``voice`` role), so busy chat
    # traffic cannot reject phone calls.
    max_concurrent_voice_queries: int = Field(default=8, ge=1, le=1000)
    max_tool_rounds: int = Field(default=3, ge=1, le=5)
    # Bounded repair of an answer that failed citation or number validation, and the least
    # time that must remain before chat starts another optional model call.
    chat_max_repairs: int = Field(default=1, ge=0, le=1)
    chat_min_step_seconds: float = Field(default=1.0, ge=0.0, le=10.0)
    # Numeric questions: sampled programs, executed on cited evidence, answer before the tool
    # loop (chat) or the single completion (voice, always one sample).
    solver_enabled: bool = True
    solver_samples: int = Field(default=3, ge=1, le=8)
    solver_exemplars_path: Path | None = None
    otlp_endpoint: str = ""
    otlp_headers: dict[str, SecretStr] = Field(default_factory=dict)
    voice_enabled: bool = False
    stt_base_url: str = "https://api.openai.com/v1"
    stt_api_key: SecretStr | None = None
    stt_model: str = "whisper-1"
    stt_language: str = Field(default="en", pattern=r"^$|^[a-z]{2,3}$")
    stt_timeout_seconds: float = Field(default=10, gt=0, le=60)
    tts_base_url: str = "https://api.openai.com/v1"
    tts_api_key: SecretStr | None = None
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"
    tts_format: Literal["pcm", "wav"] = "pcm"
    tts_pcm_sample_rate: int = Field(default=24000, ge=8000, le=48000)
    tts_speed: float = Field(default=1.0, ge=0.25, le=4.0)
    tts_timeout_seconds: float = Field(default=10, gt=0, le=60)
    max_voice_sessions: int = Field(default=16, ge=1, le=1000)
    voice_max_session_seconds: float = Field(default=900, gt=0, le=7200)
    voice_max_frame_bytes: int = Field(default=32768, ge=1024, le=1_048_576)
    voice_max_response_seconds: float = Field(default=60, gt=0, le=600)
    voice_max_answer_chars: int = Field(default=400, ge=40, le=4000)
    vad_speech_rms: int = Field(default=500, ge=1, le=32767)
    vad_min_speech_ms: int = Field(default=200, ge=20, le=2000)
    vad_barge_in_ms: int = Field(default=300, ge=20, le=2000)
    vad_trailing_silence_ms: int = Field(default=500, ge=100, le=5000)
    vad_max_utterance_seconds: float = Field(default=15, ge=1, le=60)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Reliability controls. Unset generation fields are omitted from provider requests.
    qdrant_bootstrap_on_startup: bool = False
    llm_temperature: float | None = Field(default=None, ge=0, le=2)
    llm_max_tokens: int | None = Field(default=None, ge=1, le=131072)
    llm_max_tokens_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    llm_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    # JSON merged into OpenAI-compatible chat requests for server-specific controls, e.g.
    # vLLM: {"chat_template_kwargs": {"enable_thinking": false}, "top_k": 20}.
    llm_extra_body: dict[str, Any] = Field(default_factory=dict)
    upstream_max_retries: int = Field(default=2, ge=0, le=5)
    upstream_retry_base_seconds: float = Field(default=0.2, gt=0, le=10)
    upstream_retry_max_delay_seconds: float = Field(default=5, gt=0, le=60)
    # Grounded answers: numeric provenance, optional model verifier and abstention policy.
    # Abstention thresholds are uncalibrated placeholders until fitted on FinQA dev data.
    verification_mode: Literal["off", "flag", "enforce"] = "enforce"
    verification_relative_tolerance: float = Field(default=0.0, ge=0, le=0.05)
    verification_max_rounding_ratio: float = Field(default=0.05, ge=0, le=0.5)
    groundedness_verifier: Literal["off", "lettucedetect"] = "off"
    groundedness_verifier_url: str = ""
    groundedness_verifier_api_key: SecretStr | None = None
    groundedness_verifier_timeout_seconds: float = Field(default=1.5, gt=0, le=10)
    groundedness_verifier_min_score: float = Field(default=0.5, ge=0, le=1)
    abstain_min_top_score: float | None = None
    abstain_min_citation_coverage: float = Field(default=0.0, ge=0, le=1)
    abstain_max_tool_errors: int | None = Field(default=None, ge=0)

    # Query planning (planning/*). planner_enabled=false restores single-query retrieval.
    planner_enabled: bool = True
    planner_rewrite_mode: Literal["llm", "deterministic"] = "llm"
    planner_rewrite_timeout_seconds: float = Field(default=1.5, gt=0, le=10)
    planner_rewrite_max_chars: int = Field(default=400, ge=50, le=1000)
    planner_decompose: bool = True
    planner_llm_decompose: bool = False
    planner_max_subqueries: int = Field(default=4, ge=1, le=4)
    planner_voice_max_subqueries: int = Field(default=2, ge=1, le=4)
    planner_max_concurrency: int = Field(default=4, ge=1, le=8)
    planner_rrf_k: int = Field(default=60, ge=1, le=1000)
    planner_gazetteer_path: Path | None = None
    planner_company_group_prefix: str = Field(default="company:", max_length=64)
    planner_hard_company_filter: bool = False
    decision_backend: Literal["heuristic", "laya"] = "heuristic"
    decision_url: str = ""
    decision_api_key: SecretStr | None = None
    decision_chat_timeout_seconds: float = Field(default=0.4, gt=0, le=0.4)
    decision_voice_timeout_seconds: float = Field(default=0.15, gt=0, le=0.15)
    decision_min_confidence: float = Field(default=0.6, ge=0, le=1)

    # External structured evidence (external/*): official SEC EDGAR and FRED/ALFRED APIs.
    # Off by default; never offered to voice or closed-corpus benchmarks.
    external_data_enabled: bool = False
    external_required_group: str = Field(default="", max_length=256)
    external_allowed_tenants: list[str] = Field(default_factory=list, max_length=100)
    external_max_calls_per_turn: int = Field(default=2, ge=1, le=5)
    external_max_facts_per_call: int = Field(default=8, ge=1, le=12)
    external_timeout_seconds: float = Field(default=8, gt=0, le=30)
    external_cache_ttl_seconds: float = Field(default=900, ge=0, le=86400)
    external_cache_max_bytes: int = Field(default=64_000_000, ge=0, le=1_000_000_000)
    external_max_response_bytes: int = Field(default=16_000_000, ge=65_536, le=64_000_000)
    external_breaker_failures: int = Field(default=5, ge=1, le=100)
    external_breaker_reset_seconds: float = Field(default=30, gt=0, le=3600)
    sec_enabled: bool = True
    # SEC fair access: declare a contact; at most 10 requests/second across all replicas.
    sec_user_agent: str = Field(default="", max_length=200)
    sec_max_requests_per_second: int = Field(default=5, ge=1, le=10)
    fred_enabled: bool = True
    fred_api_key: SecretStr | None = None
    fred_max_requests_per_minute: int = Field(default=60, ge=1, le=120)

    # MCP adapter (mcp_adapter/*): Streamable HTTP at /mcp, OAuth resource server only.
    mcp_enabled: bool = False
    mcp_resource_url: str = Field(default="", max_length=2048)
    mcp_audience: str = Field(default="", max_length=2048, pattern=r"^\S*$")
    mcp_required_scopes: list[str] = Field(default_factory=list, max_length=8)
    mcp_allowed_origins: list[str] = Field(default_factory=list, max_length=16)

    # Security: PII redaction (security/pii.py). Off by default; deterministic regex + checksum.
    pii_mode: Literal["off", "redact", "block"] = "off"
    # Empty means every PiiKind.
    pii_kinds: list[str] = Field(default_factory=list, max_length=16)
    pii_allow_email_domains: list[str] = Field(default_factory=list, max_length=64)
    # Also scan the validated answer before it leaves the service.
    pii_scan_responses: bool = True

    # Security: token-bucket quotas (security/ratelimit.py). ``rate_limit_per_minute`` stays
    # the per-principal chat limit so existing deployments keep their behavior.
    rate_limit_chat_tenant_per_minute: int = Field(default=600, ge=1)
    # The phone service calls the engine as one principal for every caller.
    rate_limit_voice_principal_per_minute: int = Field(default=300, ge=1)
    rate_limit_voice_tenant_per_minute: int = Field(default=300, ge=1)
    rate_limit_admin_principal_per_minute: int = Field(default=30, ge=1)
    rate_limit_admin_tenant_per_minute: int = Field(default=120, ge=1)
    rate_limit_capacity: int = Field(default=50_000, ge=100, le=500_000)

    # Observability: tamper-evident audit trail (observability/audit.py). None disables it.
    audit_log_path: Path | None = None
    audit_hmac_key: SecretStr | None = None
    audit_fsync: bool = True

    # Retrieval: TableBoost (retrieval/table_boost.py). Opt-in until a dev ablation confirms it.
    table_boost_enabled: bool = False
    table_boost_candidates: int = Field(default=20, ge=1, le=100)
    table_boost_apply_to_voice: bool = False

    # Retrieval: Qdrant ANN profile (retrieval/ann.py). "legacy" keeps the original behavior.
    qdrant_ann_strategy: Literal[
        "legacy",
        "exact_small",
        "hnsw_balanced",
        "hnsw_high_recall",
        "scalar_int8_oversample",
        "turbo4_oversample",
        "binary_oversample_rescore",
    ] = "legacy"
    qdrant_tenant_partitioned: bool = True
    qdrant_disable_global_graph: bool = False
    qdrant_fusion_method: Literal["rrf", "dbsf"] = "rrf"
    # Reciprocal rank fusion: a small k favors the top of each ranking. The weight multiplies
    # the say of meaning (dense) against keywords (sparse); raise it for a strong embedding model.
    qdrant_rrf_k: int = Field(default=2, ge=1, le=1000)
    qdrant_dense_weight: float = Field(default=1.0, gt=0.0, le=100.0)

    # Orchestration: CRAG + Self-RAG (orchestration/crag.py). Chat only; voice never uses it.
    crag_enabled: bool = False
    crag_max_refinements: int = Field(default=1, ge=0, le=2)
    crag_min_coverage: float = Field(default=0.75, gt=0.0, le=1.0)
    crag_abstain_on_insufficient: bool = True
    crag_llm_grader: bool = False

    @field_validator("audit_log_path", mode="before")
    @classmethod
    def empty_audit_log_path(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def validate_security_observability(self) -> "Settings":
        from ledger_rag.security.pii import PiiKind

        if (
            self.audit_hmac_key is not None
            and len(self.audit_hmac_key.get_secret_value().encode()) < 16
        ):
            raise ValueError("LEDGER_AUDIT_HMAC_KEY must be at least 16 bytes")
        valid = {kind.value for kind in PiiKind}
        unknown = sorted({kind for kind in self.pii_kinds if kind not in valid})
        if unknown:
            raise ValueError(
                f"LEDGER_PII_KINDS has unknown kinds; valid: {', '.join(sorted(valid))}"
            )
        for domain in self.pii_allow_email_domains:
            if not domain.strip() or "@" in domain or len(domain) > 253:
                raise ValueError("LEDGER_PII_ALLOW_EMAIL_DOMAINS entries must be bare domains")
        return self

    @model_validator(mode="after")
    def validate_retrieval_strategy(self) -> "Settings":
        if (
            self.table_boost_enabled
            and self.reranker_url
            and (self.table_boost_candidates > self.rerank_candidates)
        ):
            raise ValueError(
                "LEDGER_TABLE_BOOST_CANDIDATES must not exceed LEDGER_RERANK_CANDIDATES"
            )
        if self.qdrant_fusion_method == "dbsf" and self.qdrant_dense_weight != 1:
            raise ValueError("LEDGER_QDRANT_DENSE_WEIGHT needs LEDGER_QDRANT_FUSION_METHOD=rrf")
        if self.qdrant_ann_strategy == "legacy":
            if self.qdrant_disable_global_graph:
                raise ValueError("LEDGER_QDRANT_DISABLE_GLOBAL_GRAPH needs an ANN strategy")
            return self
        from ledger_rag.retrieval.ann import get_profile, hnsw_config, validate_dimensions

        if self.qdrant_quantization != "none":
            raise ValueError(
                "LEDGER_QDRANT_QUANTIZATION must be none when an ANN strategy is selected; "
                "the strategy owns quantization"
            )
        profile = get_profile(self.qdrant_ann_strategy)
        validate_dimensions(profile, self.embedding_dimensions)
        hnsw_config(
            profile,
            tenant_partitioned=self.qdrant_tenant_partitioned,
            disable_global_graph=self.qdrant_disable_global_graph,
        )
        return self

    @model_validator(mode="after")
    def validate_external(self) -> "Settings":
        if self.external_data_enabled and self.sec_enabled:
            agent = self.sec_user_agent.strip()
            # SEC requires a declared User-Agent with contact details; refuse to send without.
            if (
                agent != self.sec_user_agent
                or not re.fullmatch(r"[\x20-\x7e]+", agent)
                or not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", agent)
            ):
                raise ValueError("LEDGER_SEC_USER_AGENT must declare a contact e-mail address")
        for tenant in self.external_allowed_tenants:
            if not tenant or len(tenant) > 200:
                raise ValueError("External data tenant allowlist entries must be 1-200 chars")
        return self

    @model_validator(mode="after")
    def validate_mcp(self) -> "Settings":
        for scope in self.mcp_required_scopes:
            if not re.fullmatch(r"[\x21\x23-\x5b\x5d-\x7e]{1,128}", scope):
                raise ValueError("MCP scopes must be RFC 6749 scope tokens")
        for origin in self.mcp_allowed_origins:
            parsed = urlsplit(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.path:
                raise ValueError("MCP allowed origins must be bare HTTP(S) origins")
        if not self.mcp_enabled:
            return self
        parsed = urlsplit(self.mcp_resource_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path != "/mcp"
        ):
            raise ValueError("LEDGER_MCP_RESOURCE_URL must be an HTTP(S) URL whose path is /mcp")
        if self.environment == "production" and parsed.scheme != "https":
            raise ValueError("Production MCP resource URL must use HTTPS")
        if self.environment == "production" and self.auth_mode != "oidc":
            raise ValueError("Production MCP requires OIDC")
        return self

    @property
    def mcp_token_audience(self) -> str:
        """Audience MCP tokens must carry (RFC 8707); defaults to the resource URL."""
        return self.mcp_audience or self.mcp_resource_url

    @model_validator(mode="after")
    def validate_llm_fallback(self) -> "Settings":
        if not self.llm_fallback_provider:
            return self
        if self.provider == "extractive":
            raise ValueError("An LLM fallback needs a primary LLM provider, not extractive")
        if not self.llm_fallback_base_url or not self.llm_fallback_model:
            raise ValueError(
                "LEDGER_LLM_FALLBACK_BASE_URL and LEDGER_LLM_FALLBACK_MODEL are required "
                "with LEDGER_LLM_FALLBACK_PROVIDER"
            )
        validate_service_url(self.llm_fallback_base_url, https=self.environment == "production")
        reserved = sorted(LLM_RESERVED_BODY_KEYS & set(self.llm_fallback_extra_body))
        if reserved:
            raise ValueError(f"LEDGER_LLM_FALLBACK_EXTRA_BODY cannot set {', '.join(reserved)}")
        if len(json.dumps(self.llm_fallback_extra_body)) > 4096:
            raise ValueError("LEDGER_LLM_FALLBACK_EXTRA_BODY is limited to 4 KiB of JSON")
        return self

    @model_validator(mode="after")
    def validate_grounding(self) -> "Settings":
        if self.groundedness_verifier == "off":
            return self
        parsed = urlsplit(self.groundedness_verifier_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ) and not (self.environment == "development" and parsed.scheme == "http"):
            raise ValueError("Groundedness verifier requires an HTTPS URL without credentials")
        if not self.groundedness_verifier_api_key:
            raise ValueError("Groundedness verifier requires an API key")
        return self

    @field_validator("llm_extra_body")
    @classmethod
    def validate_llm_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(LLM_RESERVED_BODY_KEYS & set(value))
        if reserved:
            raise ValueError(
                f"LEDGER_LLM_EXTRA_BODY cannot set {', '.join(reserved)}; "
                "use the typed LEDGER_LLM_* settings"
            )
        if len(json.dumps(value)) > 4096:
            raise ValueError("LEDGER_LLM_EXTRA_BODY is limited to 4 KiB of JSON")
        return value

    @field_validator("planner_gazetteer_path", "seed_path", "solver_exemplars_path", mode="before")
    @classmethod
    def empty_path(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def validate_planner(self) -> "Settings":
        if self.decision_backend == "laya":
            parsed = urlsplit(self.decision_url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Laya decisions require an HTTP URL without credentials")
            if self.decision_api_key is None:
                raise ValueError("Laya decisions require LEDGER_DECISION_API_KEY")
            if self.environment == "production" and parsed.scheme != "https":
                raise ValueError("Production decision endpoint must use HTTPS")
        return self

    @model_validator(mode="after")
    def validate_deployment(self) -> "Settings":
        for endpoint in [
            self.llm_base_url,
            self.embedding_base_url,
            self.reranker_url,
            self.reranker_voice_url,
            self.qdrant_url,
            self.oidc_jwks_url,
            self.otlp_endpoint,
            self.stt_base_url,
            self.tts_base_url,
        ]:
            if endpoint:
                validate_service_url(endpoint)
        if self.chunk_profile == "v3" and not self.chunk_summary_version:
            raise ValueError("Chunk profile v3 requires LEDGER_CHUNK_SUMMARY_VERSION")
        if self.chunk_profile != "v3" and self.chunk_summary_version:
            raise ValueError("LEDGER_CHUNK_SUMMARY_VERSION applies only to chunk profile v3")
        if self.auth_mode == "demo" and (
            self.demo_token is None or len(self.demo_token.get_secret_value()) < 8
        ):
            raise ValueError("Demo auth requires LEDGER_DEMO_TOKEN of at least 8 characters")
        if self.auth_mode == "oidc" and not all(
            [self.oidc_issuer, self.oidc_audience, self.oidc_jwks_url]
        ):
            raise ValueError("OIDC issuer, audience and JWKS URL are required")
        if self.environment == "production":
            if self.auth_mode != "oidc" or self.retrieval_backend != "qdrant":
                raise ValueError("Production requires OIDC and persistent Qdrant retrieval")
            if not self.oidc_jwks_url.startswith("https://"):
                raise ValueError("Production JWKS URL must use HTTPS")
            if not self.oidc_issuer.startswith("https://"):
                raise ValueError("Production OIDC issuer must use HTTPS")
            if self.provider == "extractive":
                raise ValueError("Production requires an explicitly configured LLM")
            if not self.llm_base_url.startswith("https://"):
                raise ValueError("Production LLM endpoint must use HTTPS")
            if not self.embedding_base_url.startswith("https://"):
                raise ValueError("Production embedding endpoint must use HTTPS")
            for reranker in [self.reranker_url, self.reranker_voice_url]:
                if reranker and not reranker.startswith("https://"):
                    raise ValueError("Production reranker endpoints must use HTTPS")
            if not self.stt_base_url.startswith("https://") or not self.tts_base_url.startswith(
                "https://"
            ):
                raise ValueError("Production speech endpoints must use HTTPS")
        # Keyless local servers (vLLM, Ollama, TEI) are fine outside production.
        keys_required = self.environment == "production"
        if self.provider != "extractive":
            if not self.llm_model or not self.llm_base_url:
                raise ValueError("A remote LLM requires LEDGER_LLM_MODEL and LEDGER_LLM_BASE_URL")
            if keys_required and not self.llm_api_key:
                raise ValueError("Production requires LEDGER_LLM_API_KEY")
        if self.retrieval_backend == "qdrant":
            if not self.embedding_base_url:
                raise ValueError("Qdrant retrieval requires LEDGER_EMBEDDING_BASE_URL")
            if keys_required and not self.embedding_api_key:
                raise ValueError("Production requires LEDGER_EMBEDDING_API_KEY")
        return self


# LEDGER_* names read by other units (voice service, ledgerctl profiles, compute jobs, web).
FOREIGN_ENV_PREFIXES = (
    "LEDGER_ANTHROPIC_",
    "LEDGER_API_ORIGIN",
    "LEDGER_BENCHMARK_",
    "LEDGER_DECISIONS_",
    "LEDGER_DEPLOY_",
    "LEDGER_ELEVENLABS_",
    "LEDGER_EMBED_",
    "LEDGER_GEMINI_",
    "LEDGER_LIVE_TESTS",
    "LEDGER_LLM_SERVE_",
    "LEDGER_LLM_SESSION_",
    "LEDGER_LLM_SPECULATIVE_",
    "LEDGER_MODAL_",
    "LEDGER_PROFILE",
    "LEDGER_QWEN_",
    "LEDGER_RERANK_MODEL",
    "LEDGER_RERANK_REVISION",
    "LEDGER_RERANK_SCALEDOWN",
    "LEDGER_SECRETS_",
    "LEDGER_STARTUP_REPORT",
    "LEDGER_TEI_",
    "LEDGER_VOICE_",
    "LEDGER_WEB_",
)


# Kubernetes sets these for a Service named "ledger-reranker" and the like.
_SERVICE_LINK = re.compile(
    r"_(?:SERVICE_(?:HOST|PORT(?:_\w+)?)|PORT(?:_\d+_(?:TCP|UDP|SCTP)\w*)?)$"
)


def unknown_env_names(names: Iterable[str]) -> list[tuple[str, str | None]]:
    """``LEDGER_*`` names no setting reads, each with the setting it probably misspells."""
    fields = list(Settings.model_fields)
    unknown: list[tuple[str, str | None]] = []
    for name in sorted(names):
        upper = name.upper()
        if not upper.startswith("LEDGER_") or upper.startswith(FOREIGN_ENV_PREFIXES):
            continue
        field = upper.removeprefix("LEDGER_").lower()
        if field in Settings.model_fields:
            continue
        link = _SERVICE_LINK.search(upper)
        close = [] if link else get_close_matches(field, fields, n=1, cutoff=0.8)
        unknown.append((name, f"LEDGER_{close[0].upper()}" if close else None))
    return unknown


@lru_cache
def get_settings() -> Settings:
    """Settings from ``LEDGER_*`` environment variables only (secrets included).

    Vault-rendered secret files were removed; a leftover ``LEDGER_SECRETS_DIR`` fails
    loudly instead of starting without the credentials it used to provide.
    """
    if os.environ.get("LEDGER_SECRETS_DIR"):
        raise ValueError(
            "LEDGER_SECRETS_DIR is no longer supported; deliver secrets as environment "
            "variables (docs/SECRETS.md)"
        )
    settings = Settings()
    for name, suggestion in unknown_env_names(os.environ):
        message = f"Unknown setting {name} is ignored"
        if suggestion:
            message += f"; did you mean {suggestion}?"
            # A likely typo may leave a security control off. Unrelated names (for example
            # Kubernetes service links) only warn.
            if settings.environment == "production":
                raise ValueError(message)
        logging.getLogger(__name__).warning(message)
    return settings
