# Who uses Ledger RAG, and which external systems does it depend on?

## Question and scope

This page shows the system boundary: people, client programs and external services.
It excludes internal units. See [deployable units](containers.md).

## Summary

Ledger RAG answers financial-disclosure questions from authorized evidence for chat, phone and MCP clients.
It depends on an identity provider, model endpoints, a vector store and optional speech and public-data services.
No production deployment exists yet ([operations](../OPERATIONS.md#production-status)).

## Context diagram

```mermaid
flowchart LR
    Analyst["Analyst in a browser"] -->|"chat over HTTPS and SSE"| Ledger
    Caller["Phone caller"] -->|"call audio"| Twilio["Twilio"]
    Twilio -->|"webhook and media WebSocket"| Ledger
    Ledger -->|"transfer TwiML, REST hang-up"| Twilio
    Agent["MCP client"] -->|"Streamable HTTP tools"| Ledger
    Operator["Operator"] -->|"secrets, batch jobs, admin writes"| Ledger
    Ledger["Ledger RAG"] -->|"validate tokens"| IdP["OIDC identity provider"]
    Ledger -->|"generate and plan"| LLM["OpenAI- or Anthropic-compatible LLM"]
    Ledger -->|"embed, rerank, decide, verify"| Modal["Modal GPU endpoints and jobs"]
    Ledger -->|"filtered search, writes"| Qdrant[("Qdrant")]
    Ledger -->|"speech to text, text to speech"| Speech["Speech provider"]
    Ledger -->|"opt-in lookups, chat and MCP"| Public["SEC EDGAR and FRED/ALFRED"]
```

Text equivalent: analysts, callers through Twilio, MCP clients and operators reach Ledger RAG.
Ledger RAG validates tokens with an OIDC provider and calls an LLM and Modal-hosted model endpoints.
It searches Qdrant and calls speech and public-data services when those features are enabled.
The phone channel also tells Twilio to hang up calls or to transfer them to a person.

## Actors

| Actor | Goal | Interface | Evidence |
|---|---|---|---|
| Analyst | Ask cited questions about disclosures | Web workspace, `POST /v1/query/stream` | [CHAT_WORKSPACE.md](../CHAT_WORKSPACE.md), [api.ts](../../services/web/src/api.ts#L71-L89) |
| Phone caller | Ask a short question and hear a validated answer | Twilio number to `ledger-voice` | [ADR 0006](../adr/0006-voice-channel-service.md), [voice README](../../services/voice/README.md) |
| MCP client | Call read-only query and evidence tools | `/mcp`, opt-in with `LEDGER_MCP_ENABLED` | [MCP.md](../MCP.md) |
| Operator | Manage secrets, run Modal jobs and change documents | `ledgerctl`, Modal CLI, admin routes | [SECRETS.md](../SECRETS.md), [INGESTION.md](../INGESTION.md), [app.py](../../services/engine/src/ledger_rag/api/app.py#L430-L642) |

## External systems

| System | Use | Failure rule | Evidence |
|---|---|---|---|
| OIDC identity provider | Signs tokens with tenant, role and group claims; [claim names are configurable](../../services/engine/src/ledger_rag/core/config.py#L66-L70), default `tenant_id`, `roles`, `groups` | Unreachable JWKS returns 503 | [auth.py](../../services/engine/src/ledger_rag/security/auth.py#L39-L129) |
| LLM provider | Answers, rewrites and optional decomposition; an optional second provider for failover. A remote provider needs an [explicit model and base URL](../../services/engine/src/ledger_rag/core/config.py#L524-L528); no OpenAI URL is assumed | Answer errors fail the request. With a fallback configured, quota, open-breaker, retryable and timeout errors move to the fallback; other errors fail. Rewrite and decomposition fall back with a logged event | [providers.py](../../services/engine/src/ledger_rag/generation/providers.py#L576-L587), [router.py](../../services/engine/src/ledger_rag/generation/router.py#L1-L22) |
| Modal endpoints | TEI embeddings and reranker, Qwen LLM, Laya decisions, LettuceDetect verifier | Embedding and reranker errors fail the request. Qdrant retrieval needs `LEDGER_EMBEDDING_BASE_URL`, which has no default | [compute README](../../compute/README.md), [config.py](../../services/engine/src/ledger_rag/core/config.py#L529-L531) |
| Modal batch jobs | GPU chunking, embedding and Qdrant upload; evaluation; training | Paid runs need explicit authorization | [INGESTION.md](../INGESTION.md), [AGENTS.md](../../AGENTS.md) |
| Qdrant | Dense and sparse vectors with tenant, group and date payloads | Readiness fails; queries fail | [qdrant.py](../../services/engine/src/ledger_rag/retrieval/qdrant.py) |
| Twilio | Webhook and Media Streams for calls. With account credentials the voice service hangs up through the REST API; TwiML dials an optional transfer number | Not verified with live calls | [ADR 0006](../adr/0006-voice-channel-service.md), [app.py](../../services/voice/src/ledger_voice/app.py#L150-L168), [TwiML](../../services/voice/src/ledger_voice/app.py#L447-L460) |
| Speech provider | ElevenLabs in `ledger-voice`; OpenAI-compatible in the engine gateway | Not verified with live calls | [voice README](../../services/voice/README.md), [speech.py](../../services/engine/src/ledger_rag/voice/speech.py) |
| SEC EDGAR, FRED/ALFRED | Point-in-time public evidence, chat and MCP. SEC lookups need `LEDGER_SEC_USER_AGENT` with a contact e-mail | Explicit outcomes: timeout, unavailable or error | [EXTERNAL_DATA.md](../EXTERNAL_DATA.md), [config.py](../../services/engine/src/ledger_rag/core/config.py#L352-L362), [server.py](../../services/engine/src/ledger_rag/mcp_adapter/server.py#L174-L197) |

## Boundary rules

- Clients never import engine internals. They test against the generated [contracts](../../contracts/README.md).
- The engine derives tenant, groups and roles from the token, never from the request body.
- Documents and tool results are untrusted data ([AGENTS.md](../../AGENTS.md)).
- An optional PII screen covers questions, API-ingested documents, released corpus evidence and answers. An optional audit log records each release ([boundary.py](../../services/engine/src/ledger_rag/security/boundary.py)).

## Evidence and gaps

- **Implementation observed** in the linked source. The diagram shows code paths, not a deployed topology.
- **Unknown:** production regions, the chosen identity provider and system owners.

## Related pages

- Next: [deployable units](containers.md), then the [chat query journey](runtime/chat-query-stream.md).
