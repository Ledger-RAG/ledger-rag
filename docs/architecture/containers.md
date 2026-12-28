# Which units make up Ledger RAG, and how do they connect?

## Question and scope

This page lists the deployable and installable units and their runtime connections.
It excludes classes and modules. The [engine README](../../services/engine/README.md) lists engine packages.

## Summary

The engine is one FastAPI modular monolith that every channel calls over HTTP.
The web workspace and the voice service are clients of its public contract.
Modal hosts GPU endpoints and batch jobs, and `ledgerctl` delivers secrets to every runtime.

## Container diagram

```mermaid
flowchart LR
    Web["Web workspace: React + Nginx"] -->|"/v1/ proxy, SSE"| Engine
    Voice["ledger-voice: Pipecat, no LLM"] -->|"POST /v1/query, profile=voice"| Engine
    Engine["Engine API: FastAPI"] -->|"filtered search, small writes"| Qdrant[("Qdrant")]
    Engine -->|"embed, rerank, decide, verify"| Serving["Modal serving apps"]
    Engine -->|"chat completions or messages"| LLM["External LLM API, optional fallback"]
    Engine -->|"OTLP traces"| Obs["Collector, Prometheus, Tempo, Loki, Grafana"]
    Engine -.->|"append records, when enabled"| Audit[("Audit JSONL file")]
    Batch["Modal batch jobs"] -->|"new collection and manifest"| Qdrant
    Batch -.->|"imports engine package"| Engine
    Ctl["ledgerctl"] -->|"decrypt"| Store[("SOPS + age store")]
    Ctl -->|"inject LEDGER_* variables"| Engine
    Ctl -->|"push Modal Secrets"| Serving
```

Text equivalent: the web workspace and `ledger-voice` call the engine over HTTP.
The engine searches Qdrant, calls Modal serving apps and an external LLM, and exports traces.
When auditing is enabled, it also appends hash-chained records to a local JSONL file.
Modal batch jobs reuse engine code and write new Qdrant collections.
`ledgerctl` decrypts the secret store, injects local variables and pushes Modal Secrets.

## Units

| Unit | Responsibility | Technology | Interface | Source |
|---|---|---|---|---|
| Engine API (`ledger-rag`) | Authorize, retrieve, generate, validate and abstain for every channel | Python 3.11+, FastAPI, LangGraph, qdrant-client | `/v1/query`, `/v1/query/stream`, `/v1/documents`, `/health/*`, `/metrics`, `/mcp`; [CHAT_API.md](../CHAT_API.md) | [app.py](../../services/engine/src/ledger_rag/api/app.py) |
| In-process voice gateway | Transitional PCM and Twilio WebSocket gateway inside the engine, off by default | Engine code, `LEDGER_VOICE_ENABLED` | `/v1/voice/twilio`, `/v1/voice/stream` | [transport.py](../../services/engine/src/ledger_rag/voice/transport.py) |
| Web workspace | Show answers, sources, artifacts and live activity | React 19, TypeScript, Vite, zod, Nginx | Calls `/v1/query/stream`; Nginx proxies `/v1/` | [api.ts](../../services/web/src/api.ts), [nginx.conf](../../services/web/nginx.conf#L25-L35) |
| `ledger-voice` | Take Twilio calls and speak only validated answers or fixed phrases | Python, FastAPI, Pipecat 1.14.0, ElevenLabs | `/twilio/voice`, media WebSocket; calls `/v1/query` and `/health/live` | [app.py](../../services/voice/src/ledger_voice/app.py), [ADR 0006](../adr/0006-voice-channel-service.md) |
| Modal serving apps | Host embeddings, rerankers, a Qwen LLM, Laya decisions and a groundedness verifier | Modal, TEI, vLLM | Bearer-authenticated HTTPS endpoints | [compute README](../../compute/README.md) |
| Modal batch jobs | Build indexes, run evaluations, cache summaries and train embeddings | Modal GPU functions | `modal run` through `ledgerctl modal` | [ingestion.py](../../compute/ingestion.py), [INGESTION.md](../INGESTION.md) |
| `ledgerctl` | Store, inject and push secrets by a routing manifest | Python standard library, SOPS, age | CLI | [cli.py](../../tools/ledgerctl/src/ledgerctl/cli.py), [secrets.toml](../../config/secrets.toml), [SECRETS.md](../SECRETS.md) |
| Qdrant | Persist chunks with dense and sparse vectors and access payloads | Qdrant 1.20.0 in Compose; managed cluster otherwise | Qdrant HTTP API | [qdrant.py](../../services/engine/src/ledger_rag/retrieval/qdrant.py), [compose.yaml](../../compose.yaml) |
| Observability stack | Receive traces and serve metrics, logs, a starter dashboard and alert rules | OpenTelemetry Collector, Prometheus, Tempo, Loki, Grafana | OTLP; Prometheus scrapes the Collector and loads `alerts/*.yml`; Grafana provisions `dashboards/` | [deploy/observability](../../deploy/observability/), [prometheus.yaml](../../deploy/observability/prometheus.yaml), [OPERATIONS.md](../OPERATIONS.md#observability-data-flow) |
| Audit log (optional) | Hold the hash-chained compliance record of queries, evidence releases, admin changes, PII findings and rejections | JSONL file under a `flock`, optional HMAC key | `LEDGER_AUDIT_LOG_PATH`; `verify_audit_file`. Compose sets no path, so auditing is off there | [audit.py](../../services/engine/src/ledger_rag/observability/audit.py#L1-L29), [make_audit_logger](../../services/engine/src/ledger_rag/security/boundary.py#L64-L71) |

`contracts/` is a generated artifact, not a running unit ([contracts README](../../contracts/README.md)).
No owner is recorded for any unit.

## Dependency rules

- `voice` and `web` use the engine only through its HTTP contract ([README](../../README.md#repository-layout)).
- `compute` imports engine code so batch builds match serving.
- `ledgerctl` depends on nothing else in the repository.
- The engine keeps the synchronous request path in one process ([ARCHITECTURE.md](../ARCHITECTURE.md#1-current-system-boundaries)).

## Deployment status

| Unit | Status | Evidence |
|---|---|---|
| Engine | Runs locally and in Compose; production runtime is being defined | [OPERATIONS.md](../OPERATIONS.md#production-status) |
| `ledger-voice` | Implemented; not deployed or measured with live calls. Gates 4 and 5 need paid live runs | [modal_app.py](../../services/voice/modal_app.py), [ADR 0006](../adr/0006-voice-channel-service.md#gate-status-2026-12-28), [live gates runbook](../VOICE_LIVE_GATES.md) |
| Modal serving and jobs | Ephemeral measured runs exist; no production warm tier | [ARCHITECTURE.md](../ARCHITECTURE.md#1-current-system-boundaries), [EVALUATION.md](../EVALUATION.md) |
| Observability stack | Reference configuration with one starter dashboard and 17 alert rules; thresholds are unmeasured; no log shipper | [ARCHITECTURE.md](../ARCHITECTURE.md#5-identity-secrets-and-operations), [compose.yaml](../../compose.yaml#L72-L93) |

## Failure and tradeoffs

- The token-bucket rate limiter, admission slots, failure-audit bounds, LLM router state and write coordination are per process.
  More engine replicas need shared quotas and durable coordination ([release gates](../ARCHITECTURE.md#6-release-and-scaling-constraints)).
- `POST /v1/documents` takes a slot from the capacity that chat queries use; voice queries of a principal with the `voice` role have reserved slots ([app.py](../../services/engine/src/ledger_rag/api/app.py#L356-L374), [app.py](../../services/engine/src/ledger_rag/api/app.py#L430-L452)).
- A started index write runs to its end even if the request is cancelled, so an ingest 504 does not mean nothing was written ([qdrant.py](../../services/engine/src/ledger_rag/retrieval/qdrant.py#L364-L402)).

## Evidence and gaps

- **Implementation observed** in the linked manifests, entry points and READMEs.
- **Unknown:** unit owners, production hosting for the engine and web, and Qdrant hosting details.

## Related pages

- Next: [chat query journey](runtime/chat-query-stream.md).
- Back: [system context](context.md).
