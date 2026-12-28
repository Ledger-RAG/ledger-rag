# Operations

## Scope and safe defaults

This is a runnable API and a **single-host, single-API-replica reference
deployment**, not a certified production service. Compose starts only a non-root,
read-only API on `127.0.0.1:8080`, using memory retrieval, synthetic
`data/examples.jsonl` and the extractive provider. No GPU, model download, cloud key
or infrastructure is needed. Memory documents disappear on restart; do not ingest
real financial data in demo.

```bash
export LEDGER_DEMO_TOKEN="$(openssl rand -hex 32)"   # or: ledgerctl run -- docker compose up
docker compose config --quiet
docker compose up --build -d engine
curl --fail http://127.0.0.1:8080/health/live
curl --fail http://127.0.0.1:8080/health/ready
docker compose logs --tail=50 engine
```

Startup rejects a missing or short token. The application never loads a dotenv
file and there is no `.env` to source. For authenticated requests use
`Authorization: Bearer <token>`. The demo token grants `reader` and `admin` for
the synthetic `demo` tenant only (`LEDGER_DEMO_TENANT` and `LEDGER_DEMO_GROUPS`
change that identity).

`POST /v1/query` returns a citation-validated answer.
`POST /v1/query/stream` sends SSE evidence followed by the validated final answer;
it is **not model-token streaming**. `POST /v1/documents` ingests documents as
admin. The admin-only `PATCH /v1/documents/{id}/acl` and `DELETE /v1/documents/{id}`
change or erase one tenant document without re-embedding
([routes](../services/engine/src/ledger_rag/api/app.py#L573-L628)).
`/metrics` also requires an admin bearer identity. Health endpoints are
unauthenticated and must not be exposed beyond a trusted ingress.

Optional Compose profiles: `--profile qdrant` adds a local, unauthenticated Qdrant
for development (bound to localhost); `--profile observability` adds the local
telemetry stack described below; `--profile chat` adds the web workspace.

## Configuration and secrets

Every credential lives in one SOPS + age encrypted store and reaches a runtime only
through `ledgerctl`: local commands get child-process variables, and Modal apps get
per-app Modal Secrets. Non-secret settings per environment are committed in
`config/env/`. See [secrets and configuration](SECRETS.md) for setup, rotation and
incident response, and [ADR 0005](adr/0005-sops-age-secrets.md) for the decision.
The API reads `LEDGER_*` environment variables only. A name that no setting reads
is logged as `Unknown setting ... is ignored`; with `LEDGER_ENVIRONMENT=production`,
one that closely resembles a real setting stops startup
([get_settings](../services/engine/src/ledger_rag/core/config.py#L588-L610)).

```bash
ledgerctl status                  # what is set, missing and synced
ledgerctl run -- uv run uvicorn ledger_rag.api.app:app --port 8080 --no-access-log
ledgerctl push dev                # Modal Secrets for the dev environment
ledgerctl modal -- app list               # Modal CLI, token injected per command
```

## Production status

The production runtime (Cloudflare for the public API, Modal for GPU services and
batch jobs) is being defined; the former single-host Compose production overlay,
self-hosted Vault and Vault Agent were removed with the move to SOPS + age. Until a
production target exists, these requirements stay release gates rather than shipped
configuration: OIDC with HTTPS issuer/JWKS, persistent authenticated Qdrant, an
explicit `openai` or `anthropic` provider, HTTPS for every model endpoint, TLS at the
ingress, shared quotas and egress allowlists. `LEDGER_ENVIRONMENT=production`
already refuses to start without OIDC, Qdrant, an explicit LLM and HTTPS endpoints.
Confirm the selected model, structured-output behavior, regional availability,
retention policy and licensing with the provider before granting access to actual
financial evidence.

## Optional self-hosted inference

There is no required inference container or GPU in the demo. A separately operated
Hugging Face TEI endpoint can expose OpenAI-compatible `/v1/embeddings`, including
supported Qwen3 embedding models. Configure `LEDGER_EMBEDDING_BASE_URL` with its
HTTPS `/v1` base, model name, correct `LEDGER_EMBEDDING_DIMENSIONS`, and the
embedding credential (`LEDGER_TEI_API_KEY` in the secret manifest). Production currently requires an embedding API key even
for self-hosting, so put TEI behind an authenticated gateway. Test batching and
dimensions against the actual model; changing model or dimensions requires a new
Qdrant collection and re-embedding, not reuse of an existing collection.

The LLM and embedding base URLs have no default. API keys are optional outside
production, so keyless local servers work. The `dimensions` request field is sent
only after the server returns vectors longer than configured. A response naming
another model is rejected: names match on their last path component, ignoring
case. For a gateway alias, set `LEDGER_EMBEDDING_SPACE_ID`; the mismatch is then
only logged (`embedding_model_name_differs`). The space ID is part of the
collection identity, but the server's address is not, so moving the embedding
server does not invalidate an index.

For an LLM server without native tool calling (for example Gemma 3), set
`LEDGER_LLM_TOOL_MODE=prompted` (`native` default, `prompted` or `off`);
`LEDGER_LLM_FALLBACK_TOOL_MODE` does the same for the fallback. The mode is never
switched automatically. One repair of an answer that fails citation or number
validation is controlled by `LEDGER_CHAT_MAX_REPAIRS` (0 or 1, default 1), and
`LEDGER_CHAT_MIN_STEP_SECONDS` (default 1) is the least time left before another
optional model call; both apply to default chat and CRAG.

Numeric questions are answered from a program that runs on the cited evidence
([calculated answers](CHAT_API.md#calculated-answers)), before the tool loop (chat) or the
single completion (voice). The settings, also listed in [.env.example](../.env.example):

- `LEDGER_SOLVER_ENABLED` (default `true`) switches the route. It never runs with
  `LEDGER_PROVIDER=extractive`.
- `LEDGER_SOLVER_SAMPLES` (default 3, range 1-8) is the number of LLM calls per numeric chat
  question. They run in parallel, at most `LEDGER_MAX_CONCURRENT_QUERIES` of them per process,
  so size the model server for the extra load or set 1. Voice always uses 1.
- `LEDGER_SOLVER_EXEMPLARS_PATH` (default empty) is a JSONL file of your own solved questions.
  The four most similar ones are shown to the model. One object per line, with exactly these
  fields, up to 500 lines and 1 MB; a bad line stops the start and is named by its number:

  ```json
  {"question": "What was the gross margin in 2023?", "facts": ["net sales 2023: 900", "cost of sales 2023: 540"], "program": "(900 - 540) / 900"}
  ```

  `question` is limited to 500 characters, `facts` to 1-8 entries of 200, `program` to 300 in
  the language the prompt describes (`+ - * / **`, `>`, `table_sum("ROW")` and its variants).
  The file is shared by all tenants, so it must hold nothing confidential. Its numbers never
  support an answer.

Watch `ledger_solver_outcomes_total{profile,outcome}`: a high share of `invalid` means that
the model does not follow the format, and `provider_rejected` that the server refuses a
sampling temperature. Both cost calls without an answer; switch the route off for such a model.

For optional BGE reranking, set `LEDGER_RERANKER_URL` to the TEI HTTPS base endpoint
(the adapter appends `/rerank`), with timeout
`LEDGER_RERANKER_TIMEOUT_SECONDS=3`. Chat reranks bounded candidates; voice
bypasses reranking. The manifest routes the same TEI key to
`LEDGER_RERANKER_API_KEY` for local runs.
`LEDGER_RERANKER_VOICE_URL` is read only by the Qwen3 `VllmRerankingRetriever`
(not wired into `make_retriever`). It receives the same bearer key, is validated like
other endpoints and must use HTTPS in production. An empty URL disables reranking
for that profile instead of failing.
Validate provider/model compatibility and capacity independently; this deployment
does not ship or benchmark a TEI service, OCR pipeline, ASR, or TTS.

Query planning is on by default and uses no network unless configured. Follow-up
rewriting calls the configured LLM provider (not with `LEDGER_PROVIDER=extractive`)
with a `LEDGER_PLANNER_REWRITE_TIMEOUT_SECONDS=1.5` deadline. The optional Laya
decision tier is enabled with `LEDGER_DECISION_BACKEND=laya`, an HTTPS
`LEDGER_DECISION_URL` (the `ledger-decisions` Modal endpoint) and a
`LEDGER_DECISION_API_KEY`, which the manifest routes from the same
`LEDGER_TEI_API_KEY` as the `ledger-tei` Modal secret. Client deadlines are capped at 400 ms (chat) and 150 ms
(voice), after which heuristics decide. See
[query planning](ARCHITECTURE.md#query-planning) for the measured latency and the
deploy command.

### Self-hosted open-weight LLM (Modal vLLM)

`compute/llm.py` serves `Qwen/Qwen3.8-27B-FP8` (Apache-2.0), pinned to Hub revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, with vLLM 0.32.0 on one H100. It
follows the vLLM recipe: `qwen3` reasoning parser, `qwen3_coder` tool calls, FP8 KV
cache, `--language-model-only`, a 32,768-token context and MTP speculative decoding
(`LEDGER_LLM_SPECULATIVE_TOKENS`, default 3, 0 disables). It exists because
free-tier hosted APIs rate-limited the evaluation (see [Evaluation](EVALUATION.md)).

```mermaid
flowchart LR
    store[(SOPS store<br/>LEDGER_QWEN_API_KEY)] -->|ledgerctl push| msecret[Modal secret<br/>ledger-llm-serve]
    msecret --> auth
    api[Ledger API or eval job<br/>OpenAI provider] -->|HTTPS + bearer key| auth[BearerAuth ASGI<br/>route allowlist, body cap]
    auth -->|key digest only| vllm[vLLM OpenAI server<br/>Qwen3.8-27B-FP8, H100]
    vllm --- cache[(Volumes<br/>HF weights, compile cache)]
```

```bash
ledgerctl push dev --target modal-llm-serve           # SOPS store -> Modal secret
uv run --group compute modal run compute/llm.py::download_weights
uv run --group compute modal deploy compute/llm.py
uv run --group compute modal run compute/llm_bench.py --phases cold,controls
```

`BearerAuth` (`compute/llm_middleware.py`) leaves only `GET /health` open. It
allowlists the OpenAI routes plus `/metrics` and `/ledger/startup` (the cold-start
breakdown), bounds request bodies, and logs no headers or keys. Point the API at it
with `LEDGER_PROVIDER=openai`, `LEDGER_LLM_BASE_URL=https://<workspace>--ledger-llm-serve-serve.modal.run/v1`
and `LEDGER_LLM_MODEL=Qwen/Qwen3.8-27B-FP8`. Server-specific controls go through
`LEDGER_LLM_EXTRA_BODY`, a JSON object of at most 4 KiB merged into each request.
It cannot override typed fields such as `model`, `messages`, `tools`, `temperature`
or `max_tokens`. For grounded answers, disable thinking with
`{"chat_template_kwargs":{"enable_thinking":false}}`. The provider strips leaked
`<think>` blocks and rejects a reasoning-only reply with an actionable error.

Measured in bench run `6e847a91` (H100 80GB HBM3, no compile cache
yet):

| Phase | Seconds |
|---|---:|
| Scheduling and image pull | 4.0 |
| Weights load | 20.8 |
| `torch.compile` | 35.7 |
| CUDA graph capture | 152.0 |
| Engine init (total) | 370.3 |
| Process start to ready | 455.1 |
| Client-observed cold start | 459.7 |

The first request after ready had a TTFT of 1.03 s. With
`enable_thinking: false`, a 64-token probe returned content and no reasoning.
With the default, and with template `reasoning_effort` of `low`, `medium` or
`xhigh`, the same probe returned only reasoning. A request-level
`reasoning_effort: "high"` is rejected with HTTP 400 (the template supports `low`,
`medium` and `xhigh`). The single-stream, concurrency, long-context and MTP
acceptance phases have not been measured yet.

Costs: `min_containers=0` with a 5-minute scaledown window and `max_containers=1`.
Idle cost is zero, but the first request after scale-down waits through the cold
start above. Keep the app warm only for the duration of an evaluation run.

## Telemetry and diagnostics

`LEDGER_OTLP_ENDPOINT` is an OTLP/HTTP base URL; the application appends
`/v1/traces`. The local Compose Collector base is
`http://otel-collector:4318` (`--profile observability`). That profile reads two
ignored local files: `deploy/observability/private/metrics-token` (an admin bearer token for the
authenticated `/metrics` scrape; locally the demo token) and
`deploy/observability/private/grafana-admin-password`. Keep them `0600`, never commit them, and
remember `deploy/observability/private/` is excluded from the image. The optional Langfuse Cloud trace base is
`https://cloud.langfuse.com/api/public/otel` (select the correct region). For
Langfuse, set `LEDGER_OTLP_HEADERS` to a JSON object with the required
`Authorization: Basic ...` and `x-langfuse-ingestion-version: 4` headers; declare it
in the secret manifest and rotate it like any other secret. See [Langfuse OTLP docs](https://langfuse.com/integrations/native/opentelemetry).
This exporter sends traces only. The service creates HTTP, RAG, reranking and
voice-stage spans, but not full GenAI prompt/completion or per-provider call
semantics; this is not yet a full
Langfuse LLM-observability integration. Do not send sensitive prompt/document
content. Restart the API after rotating headers; settings/exporters are startup-only.

Collector exports traces to Tempo over OTLP,
accepts OTLP logs and exports them to Loki's `/otlp` endpoint, and combines OTLP
metrics with authenticated `/metrics` scrapes. Prometheus scrapes Collector
`:8889`; Grafana provisions all three data sources.

Application structlog JSON goes to **process/container output** with request/trace
IDs and no request body. It is not automatically shipped to Loki: install a reviewed
host log forwarder (e.g. Alloy/Fluent Bit), parse JSON, redact at source, and send OTLP
logs to Collector. No Docker socket or unrestricted host-log mount is supplied.
Collector retains HTTP metadata plus fixed graph stage/tool/profile enums,
numeric/boolean retrieval/citation/outcome fields and `rag.plan.*` planner enums,
counts, confidences and timing
([allowlist](../deploy/observability/otel-collector.yaml#L21-L26)). Model strings, prompts, tool
arguments and outputs are not allowlisted. It drops other span attributes and
log bodies as defense in depth;
this is not proof of complete PII redaction. Review resource attributes, span
names, labels, exception strings, and ingress logs too. Never log JWTs, API keys,
queries, documents, or financial amounts. Separate security audit records from
debug telemetry, with least-privilege access, retention controls and an immutable
external audit sink; request JSON logs alone are not a compliance-grade audit trail.

Available metrics: `ledger_http_requests_total`,
`ledger_http_duration_seconds`, `ledger_retrieval_seconds`,
`ledger_generation_seconds`, `ledger_abstentions_total`,
`ledger_citation_validation_failures_total{reason}`,
`ledger_solver_outcomes_total{profile,outcome}`, `ledger_reranker_seconds`
(when a reranker is configured) and (Qdrant backend)
`ledger_qdrant_rejected_points_total{reason}`. The last counts retrieved points
dropped as `invalid_payload` (schema corruption), `missing_acl`, `pending_write`
(an unpublished chunk despite the server filter), `filter_violation` (tenant/ACL/
as-of mismatch despite the server filter) or `invalid_score`; search refills
`top_k` from the remaining fused candidates and logs `qdrant_points_rejected`
with counts only, never payloads or point IDs. Any non-zero rate signals index
corruption or a filter bug and should page. `ledger_stream_outcomes_total{outcome}`
counts finished SSE answer streams as `answered`, `abstained`, `cancelled` or an
error code; a stream that fails after its first event keeps HTTP 200, so the
`LedgerStreamFailureRatio` alert watches this counter. When the in-process voice gateway is
enabled, the same registry adds `ledger_voice_*` session, turn, STT, TTS
first-byte, first-audio and barge-in metrics
([voice metrics](../services/engine/src/ledger_rag/voice/metrics.py)).
Alert on HTTP 5xx/429, p95/p99 latency, scrape failures,
Qdrant disk exhaustion, rising abstentions, and provider timeouts. Prometheus
retains 15 days; Loki/Tempo retain seven days with local storage in this reference.
A starter Grafana dashboard (`deploy/observability/dashboards/`) and Prometheus alert rules
(`deploy/observability/alerts/`) ship with the observability profile; their thresholds are
unmeasured starting points. No managed SIEM or measured SLO compliance is implied.

### Observability data flow

```mermaid
flowchart LR
    Spans["HTTP / RAG / voice spans"] --> Trace["Collector: allowlist + batch"]
    Trace --> Tempo["Tempo"]
    Metrics["API metrics: authenticated scrape"] --> Receiver["Collector Prometheus receiver"]
    Receiver --> Exporter["Collector metrics endpoint"]
    Exporter --> Prometheus["Prometheus"]
    JSON["Application JSON: process/container output"] --> Local["Local container logs"]
    JSON -. "forwarder NOT configured" .-> Logs["Collector OTLP log receiver"]
    Logs --> Redact["Redact body + allowlist"]
    Redact --> Loki["Loki"]
    Tempo --> Grafana["Grafana provisioned data sources"]
    Prometheus --> Grafana
    Loki --> Grafana
```

Solid paths reflect shipped configuration, not a verified cloud deployment.
The dashed log path is missing infrastructure, not automatic log delivery.
The Collector retains HTTP/error metadata plus the allowlisted RAG and planner
attributes; voice, reranker and verifier span attributes are dropped by the
default export pipeline.
Direct Langfuse export is an explicit alternative configuration, not a second
simultaneous sink shown here. Prompt capture remains disabled.

## TLS, zero trust, and cloud rollout

For batch indexing, use the [Modal ingestion runbook](INGESTION.md). The job
receives a dedicated database credential through the `ledger-ingestion` Modal
Secret delivered by `ledgerctl push`, performs embeddings and uploads in
one GPU container, and leaves Qdrant persistence outside that container. Serving
selects a verified cloud-built index with `LEDGER_QDRANT_URL`,
`LEDGER_QDRANT_COLLECTION` and `LEDGER_EMBEDDING_SPACE_ID`.

Expose only a TLS ingress/API gateway, enforce modern TLS, request/body limits,
OIDC policy, shared per-tenant rate quotas, and egress allowlists. For Kubernetes,
use cert-manager with a reviewed ACME or private-CA issuer; renew certificates
before expiry. On a cloud service, use its managed certificate and workload
identity capabilities instead of copying long-lived credentials onto nodes.
Neither a cluster, cert-manager installation, nor cloud IAM is shipped here.

Use a dedicated namespace/service account, default-deny ingress/egress network
policies, and narrowly permit ingress-to-API 8080, API-to-Qdrant 6333,
API-to-Collector 4318, DNS, and approved HTTPS identity/model
endpoints. Also permit Collector-to-API, Tempo/Loki and Prometheus-to-Collector.
Standard Kubernetes NetworkPolicy cannot securely allowlist changing external
FQDNs; use an egress proxy or FQDN-aware CNI. Disable service-account token
automount unless workload identity needs it; restrict shell/exec permissions and
run inference/storage/telemetry in separate trust zones.

OIDC accepts RS256/ES256 and requires issuer, audience, expiration, issued-at,
subject, and a tenant claim; roles and groups are lists of strings (at most 32 and
128). `LEDGER_OIDC_TENANT_CLAIM`, `LEDGER_OIDC_ROLES_CLAIM` and
`LEDGER_OIDC_GROUPS_CLAIM` (defaults `tenant_id`, `roles`, `groups`) take an exact
claim name or a dotted path such as `realm_access.roles`. For a single-tenant
install, `LEDGER_OIDC_DEFAULT_TENANT` covers tokens without a tenant claim
([authenticate](../services/engine/src/ledger_rag/security/auth.py#L49-L129)).
Readers query; admins ingest, change document ACLs, delete documents and scrape
metrics. Authorization derives tenant and
groups from verified claims, not user input. Review IdP role/group mapping and
test cross-tenant isolation before onboarding customers. Enforce access and
revocation at ingestion and retrieval; retrieval filters do not replace data
governance or an authorization review.

## Health, capacity, and failure handling

Use `/health/live` for liveness and `/health/ready` for readiness.
Readiness must gate load-balancer traffic; it is not a remote LLM accuracy or
provider-availability guarantee. Use separate synthetic identity/model probes.
Readiness is **read-only and lock-free**: one collection-info read validates
reachability, vector/sparse schema, embedding identity and quantization. It never
creates or alters a collection and does not wait behind writers. A missing
collection is reported unready, and each new reason is logged once as
`retrieval_not_ready`. With auditing on, readiness also returns 503 when the audit
log cannot be read or extended or its filesystem is full. Provision explicitly: set
`LEDGER_QDRANT_BOOTSTRAP_ON_STARTUP=true` to create a missing collection with its payload
indexes at startup, ingest documents (the write path provisions the same way),
or build a staged collection with the [ingestion runbook](INGESTION.md). An
existing collection is validated and never migrated in place, except that
bootstrap and uploads create any missing payload index, including `pending_write`.
If an older collection is served read-only by a server that forbids unindexed
filters (strict mode), run bootstrap or one upload first.
The image's healthcheck uses installed Python, not a nonexistent curl binary.
Minimal infrastructure images without guaranteed HTTP clients have no pretend
curl/wget healthchecks. Probe their HTTP health
endpoints from your orchestrator instead.

Suggested Kubernetes settings: startup probe every 5s with 24 failures allowed,
liveness every 15s (three failures), readiness every 5s (three failures), all with
3s timeouts; allow at least 30s termination grace and drain active SSE connections.
Use non-root UID/GID 10001, read-only root filesystem, dropped capabilities,
no privilege escalation, and a writable bounded `/run/ledger-runtime` tmpfs.
Apply namespace quotas/LimitRanges and pod disruption budgets in the actual
cluster; no Kubernetes manifests are claimed to be installed.

Compose limits API to 1 CPU/768 MiB, concurrency to the app default 32 (plus 8
slots reserved for `profile=voice` queries of principals with the `voice` role,
`LEDGER_MAX_CONCURRENT_VOICE_QUERIES`), and Qdrant to 2 CPU/2 GiB; these are
**starting budgets, not capacity measurements**. A query or stream with no free
slot gets 503. The engine image keeps idle connections for 75 s. Run one uvicorn
worker and **one API replica** for this reference. Do not enable horizontal
autoscaling or multiple workers: document writes are serialized only inside one
instance (searches never wait for them).

`POST /v1/documents` has its own deadline, `LEDGER_INGEST_DEADLINE_SECONDS`
(default 600), and returns 504 when it passes. A 504 does **not** mean "not
written": a write that has started finishes in the background
(`qdrant_write_detached`, then `qdrant_write_settled`). An immediate re-send waits
for it and can time out too. Shutdown waits up to 30 s for running writes.

An interrupted replacement affects only its own document. Unfinished chunks carry
`pending_write`, which every search filters out, so a failure leaves either the
previous version served or that one document hidden, across instances and
restarts; a half-replaced version is never shown. A document is briefly invisible
while it is replaced. **Send the same upload again** to repair it. An ACL change, a
delete or another upload that finishes while a document is being embedded wins: the
older upload gets HTTP 409 (`write_conflict`) and changes nothing. Other documents of
the same batch may already be published. Within one process this always holds. Across
processes it is a check before writing, not a distributed lock: an admin change that
lands in the instant between that check and the first rewritten chunk of an unchanged
text can be overwritten, and deleting a document that is not stored yet does not stop
its first upload elsewhere. After an urgent restriction, read the document back. Failed writes log
`qdrant_write_failed`, and retrieval failures carry a `reason` code.

When re-sending is not possible at once, list interrupted uploads, then settle them:

```bash
ledgerctl run -- uv run python scripts/release_qdrant_write_lease.py
ledgerctl run -- uv run python scripts/release_qdrant_write_lease.py --confirm-reconciled
```

The first only reports. `--confirm-reconciled` publishes versions whose chunks were
all stored and deletes leftovers beside a version that is still served; anything
still listed must be sent again or deleted. It is safe while the API runs, although
an upload running at that moment can then fail with a conflict. Exit codes: 0 none
left, 1 some left, 2 collection unusable.

Upstream **retries** cover only idempotent computations: LLM, embedding and
reranker HTTP calls. 408/425/429/500/502/503/504/529 and transport errors
(connect, read timeout) are retried up to `LEDGER_UPSTREAM_MAX_RETRIES` (default
2) with full-jitter backoff, `uniform(0, min(max, base·2^attempt))`
(`LEDGER_UPSTREAM_RETRY_BASE_SECONDS` 0.2, `LEDGER_UPSTREAM_RETRY_MAX_DELAY_SECONDS`
5). A `Retry-After` header (seconds or HTTP date) sets the minimum delay; if it
exceeds the max delay, the call fails at once. A retry starts only if the delay plus
0.25s still fits before the request deadline (`LEDGER_QUERY_DEADLINE_SECONDS`).
The `voice` profile is capped at **one** retry. Other 4xx statuses fail fast.
Each retry logs `upstream_retry` (operation, attempt, status, delay; no content).
A retried LLM 5xx or timeout may be **billed twice**; set the cap to 0 if that
matters. Qdrant searches are never retried. Each idempotent step of a document
write is repeated while Qdrant is unavailable, for up to 30 s
(`qdrant_write_retry`).

Horizontal scaling requires a distributed index coordinator, durable ACL
versioning, and a transactional ingestion outbox/reconciliation mechanism first.
Then implement **shared** gateway quotas and test multi-replica failure/race
behavior: the current limiter/concurrency control is process-local and multiplying
replicas multiplies its allowance. Persistent Qdrant or a gateway alone does not
resolve the index-consistency issue. Size Qdrant using real embedding dimensions,
index overhead, corpus size and replication.

**Unmeasured planning targets:** 99.9% monthly API availability, chat p95 final
answer under 8s, voice p95 under 3s for the validated final answer, and retrieval
p95 under 500ms. Provider/network tails, reranking, cold starts and prompt length
may violate these; measure end-to-end before committing an SLO. SSE evidence
arrival is not time-to-first-model-token or ASR/TTS latency. Set explicit upstream
timeouts, per-tenant spending budgets, retry ceilings and overload responses.

## Enterprise security, resilience & retrieval controls

All new enterprise controls are configured via `LEDGER_*` environment variables in
`services/engine/src/ledger_rag/core/config.py`. PII screening, auditing, the fallback
LLM, TableBoost, ANN profiles and CRAG are off by default. The token-bucket limiter is
always on and adds per-tenant ceilings that the earlier limiter did not have:

- **Token-bucket rate limiting (`security/ratelimit.py`):** Per-tenant and
  per-principal token buckets separated by `chat`, `voice` and `admin` scopes
  (`LEDGER_RATE_LIMIT_PER_MINUTE`, `LEDGER_RATE_LIMIT_CHAT_TENANT_PER_MINUTE`,
  `LEDGER_RATE_LIMIT_VOICE_*`, `LEDGER_RATE_LIMIT_ADMIN_*`, `LEDGER_RATE_LIMIT_CAPACITY`).
  A request must hold the route's role before it spends one principal and one tenant
  token, so callers without the role never drain the role's buckets. An empty bucket
  returns 429; a full key table returns 503. REST and SSE queries with `profile=voice`
  from a principal with the `voice` role, and the in-process voice gateway, spend `voice`
  (default 300 per minute per principal and per tenant; the phone service is one principal
  for all callers and needs the roles `reader` and `voice`). The same role gives access to
  the slots reserved for calls (`LEDGER_MAX_CONCURRENT_VOICE_QUERIES`); other principals
  may use the voice profile within their chat quota. Other queries
  and MCP spend `chat`; document and metrics routes spend `admin`. Role, auth and
  rate-limit rejections write at most 10 audit records per (event, outcome, principal)
  per 60 s window per process. The rest are counted and written as `summary` records
  (`suppressed=N`) when the window ends, on key eviction and at API shutdown
  ([identity](../services/engine/src/ledger_rag/api/app.py#L304-L345),
  [FailureAuditGate](../services/engine/src/ledger_rag/security/boundary.py#L114-L180),
  [flush_failures](../services/engine/src/ledger_rag/security/boundary.py#L189-L205)).
  After admission, `RequestMiddleware` emits `X-RateLimit-Limit`,
  `X-RateLimit-Remaining`, `X-RateLimit-Reset` and, on denial, `Retry-After`.
- **Financial-safe PII policy (`security/pii.py`):** `LEDGER_PII_MODE` (`off`,
  `redact`, `block`), `LEDGER_PII_KINDS`, `LEDGER_PII_ALLOW_EMAIL_DOMAINS`,
  `LEDGER_PII_SCAN_RESPONSES`. Applied at query ingress (REST, SSE, MCP, voice),
  document ingestion (title, text and source of `POST /v1/documents`; the corpus
  pipeline does not screen), and egress: the SSE `evidence` event, MCP search citations
  and the final answer. Citation title, quote and source are screened; an external
  citation whose source would change is withheld. `block`
  drops flagged citations and turns a flagged answer into an abstention, while preserving
  financial figures, percentages, CIKs, CUSIP/ISIN/SEDOL and space-separated table
  numbers. A space-separated SSN is matched only next to an SSN cue; a phone number
  written only with spaces or parentheses needs a phone cue or an international `+`
  form. Raw PII values are never logged or echoed.
- **Tamper-evident audit trail (`observability/audit.py`):** Set
  `LEDGER_AUDIT_LOG_PATH` (optional `LEDGER_AUDIT_HMAC_KEY` >= 16 bytes,
  `LEDGER_AUDIT_FSYNC=true`) to write a SHA-256/HMAC hash-chained, `fcntl.flock`-locked
  JSONL log (`verify_audit_file`) for `AUTH_FAILURE`, `RATE_LIMITED`, `PII_REDACTION`,
  `QUERY` (an `evidence_disclosed` record before the SSE `evidence` event and one
  before every answer or MCP search result), `DOCUMENT_INGEST`, `ACL_CHANGE` and
  `DOCUMENT_DELETE`. Principal subject, tenant and roles that are not plain tokens are
  recorded as `hmac-` pseudonyms with the HMAC key, else as `sha256-` digests
  ([pseudonymize_identifier](../services/engine/src/ledger_rag/observability/audit.py#L126-L139)).
  Admin mutations write a `pending` record before the change and
  the outcome after it; a missing outcome means the operator must reconcile. Fails
  closed on sink error: REST returns HTTP 500 `"Audit log unavailable"`, SSE sends
  `error`, MCP returns its fixed service error and voice closes the session
  ([record_mutation](../services/engine/src/ledger_rag/api/app.py#L486-L507)). A torn final line left by a crash
  is moved to `<log>.torn` (`audit_torn_tail_quarantined`) and noted in the chain as
  `audit_recovery`. Verify a log with
  `uv run python -m ledger_rag.observability.audit verify <log>`
  (`--expected-head` checks an externally anchored hash; an HMAC log needs
  `LEDGER_AUDIT_HMAC_KEY`; exit 1 means broken;
  [main](../services/engine/src/ledger_rag/observability/audit.py#L706-L718)).
- **Failover LLM router (`generation/router.py`):** Configure
  `LEDGER_LLM_FALLBACK_{PROVIDER,BASE_URL,API_KEY,MODEL,EXTRA_BODY}`,
  `LEDGER_LLM_{PRIMARY,FALLBACK}_{RPM,TPM,RPD}`, and `LEDGER_LLM_BREAKER_*`. Fails
  over only on quota exhaustion, open circuit, retryable upstream errors, or a
  provider using up its share of the request deadline (part is reserved for the
  fallback); auth, bad-request and invalid-response errors propagate immediately.
- **Retrieval & orchestration controls:** `LEDGER_TABLE_BOOST_ENABLED` (CPU
  table/period/scale reranker, outermost wrapper, voice-bypassed by default),
  `LEDGER_QDRANT_ANN_STRATEGY` (`legacy`, `exact_small`, `hnsw_balanced`,
  `hnsw_high_recall`, `scalar_int8_oversample`, `binary_oversample_rescore`; a
  strategy requires `LEDGER_QDRANT_QUANTIZATION=none` and stamps the effective HNSW
  settings into the collection identity, and `legacy` refuses an ANN-provisioned
  collection, so changing strategy needs a new collection), and
  `LEDGER_CRAG_ENABLED` (chat-only bounded Corrective/Self-RAG with deadline guard;
  voice never enters CRAG).
- **Prometheus & Grafana (`deploy/observability/`):** Engine now emits
  `ledger_reranker_seconds` (by `profile`) and
  `ledger_citation_validation_failures_total` (by `reason`), used by 22 panels in five
  rows of `dashboards/ledger-overview.json` and 17 rules in `alerts/ledger-alerts.yml`.

## Backup, restore, and cost controls

* Qdrant: create collection snapshots through an authenticated admin workflow,
  copy them to encrypted/versioned object storage, retain source documents and
  embedding-model/version metadata, then restore into an isolated compatible
  server and test ACL filters and known retrieval fixtures. Do not rely on copying
  a live volume. Upserts/replacements are not a cross-system transaction.
* Secrets: push the private SOPS store to its remote after each change and keep
  the offline age backup; restore by cloning the store and importing the identity
  (see [secrets](SECRETS.md#rotation-and-incident-response)).
* Grafana/Prometheus/Loki/Tempo: back up configuration and required persistent
  data with application-aware snapshots; use managed/object storage for HA.
  Local bootstrap files under `deploy/observability/private/` are not a backup target.

Proposed, **unverified** recovery objectives are RPO 24h/RTO 4h. Test restoring
from off-host backups and record actual results before promising them. Avoid
`docker compose down -v`: it destroys persistent data. For rollout, build a fresh
image, deploy by immutable digest, pause ingestion, drain/stop the old single
instance, then check readiness, index reconciliation and authenticated fixtures
before resuming traffic. Do not overlap writable replicas in this reference.
Keep the previous image/config for rollback; collection
or embedding migrations may require restoring compatible snapshots too.

Track LLM input/output tokens, embedding volume, reranker inference/GPU hours,
Qdrant RAM/disk/replication, telemetry cardinality/retention, cloud egress, and
backup costs. The demo has no paid inference costs; production cost per query and
accuracy are not measured. Enforce gateway tenant budgets and provider caps;
re-embedding a corpus can cost more than serving it. Make a tenant-safe cache and
shared limiter explicit follow-up infrastructure, not assumed features.

## CI and verified baseline

CI runs locked `uv sync`, Ruff, strict mypy, import-linter module boundary contracts
(once, on Python 3.12; [ci.yml](../.github/workflows/ci.yml#L140-L142)), pytest on Python 3.11–3.13, package
build, a threshold-gated synthetic evaluation (`ledger_rag.evaluation.harness --smoke`),
image build and Compose schema validation. Synthetic smoke gates are not an
independent real-world quality benchmark. Each pytest job also runs a Qdrant
service ([ci.yml](../.github/workflows/ci.yml#L116-L122)). The write-path tests use
it when `LEDGER_TEST_QDRANT_URL` is set (skipped otherwise), naming collections
with `LEDGER_TEST_QDRANT_PREFIX` (default `ledger-test`). The production Docker image
uses frozen, no-dev, non-editable installation in a separate builder. Secret
scanning uses the pinned Gitleaks CLI for checkout and full history; it does not
depend on a paid organization Action license. No image publishing/cloud
deployment occurs automatically.

On pull requests and branch pushes, a `changes` job runs the web, Python-quality
and image jobs only when their inputs change (filters in
[ci.yml](../.github/workflows/ci.yml)); a skipped job reports success. Secret
scanning always runs; every push to `main` or a tag, any change to the workflow and
a failed change detection run every job. Require the `ci-ok` check, which fails if
any job failed or was cancelled: a skipped matrix job reports only `quality`, so a
required `quality (3.11)` check would wait forever. Each `quality` matrix job fails
after 30 minutes, so a hung test cannot idle for hours
([timeout](../.github/workflows/ci.yml#L109-L110)).

Container tags and manifest digests were checked against their registries on
2026-10-31: uv 0.13.6, Python 3.11.14, Qdrant 1.20.0, Collector 0.164.0, Prometheus 3.15.1, Grafana 13.3.0, Loki 3.7.9,
Tempo **2.10.10**, Gitleaks 8.30.1. Tempo 2 is intentional for the lightweight
monolithic config; Tempo 3 requires a different architecture/config and is not a
drop-in replacement. Pinned availability is not a vulnerability attestation:
scan images, patch/retest regularly, verify model/server metadata compatibility,
and update digests through reviewed dependency changes.

Official references (web docs, not Context7 verification):
[SOPS age identities](https://getsops.io/docs/usage/identities/age/),
[Collector configuration](https://opentelemetry.io/docs/collector/configuration/),
[Tempo configuration](https://grafana.com/docs/tempo/latest/configuration/),
[TEI quick tour](https://huggingface.co/docs/text-embeddings-inference/quick_tour),
[Compose merge rules](https://docs.docker.com/reference/compose-file/merge/).
