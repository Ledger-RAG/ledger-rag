# What happens when an analyst asks a question in the chat workspace?

## Question and scope

This page traces one `POST /v1/query/stream` request with `profile=chat`.
It starts at the web workspace and ends at the final `done` or `error` event.
It excludes ingestion, the MCP adapter, the voice channel and SEC/FRED tool internals.
The [chat API contract](../../CHAT_API.md) defines every event field. This page does not repeat it.

## Summary

The engine derives tenant, groups and the publication cutoff from the authenticated principal before any search.
It streams safe `activity` events and one `evidence` event, then one validated answer or an explicit abstention, then `done`.
A failure after the stream starts produces one `error` event and no `answer` or `done`.
When enabled, a PII screen and a hash-chained audit record gate every text that leaves the engine.

## Trigger, preconditions and outcome

| Item | Rule | Evidence |
|---|---|---|
| Trigger | The workspace sends `question`, `profile: "chat"`, `top_k: 5`, `history` and an optional `as_of`. | [`streamAnswer`](../../../services/web/src/api.ts#L71-L89) |
| Identity | Demo mode compares one bearer token. OIDC mode requires `sub`, `exp`, `iat`, `iss`, `aud` and a tenant from the configured tenant claim (default `tenant_id`) or the configured default tenant. | [`Authenticator`](../../../services/engine/src/ledger_rag/security/auth.py#L39-L129) |
| Permission, then quota | The principal must hold the `reader` role. Only then does it spend one token from the bucket of the request's profile (chat here), so a caller without the role never drains the role's buckets. | [`identity`](../../../services/engine/src/ledger_rag/api/app.py#L304-L345) |
| Input bounds | The question has 1 to 4,000 characters. `top_k` is 1 to 10. History has at most 12 messages and 32,000 characters. Unknown fields are rejected. | [`QueryRequest`](../../../services/engine/src/ledger_rag/core/models.py#L217-L233) |
| Optional controls | `LEDGER_PII_MODE` is `off` by default. `LEDGER_AUDIT_LOG_PATH` is unset by default, which turns auditing off. | [settings](../../../services/engine/src/ledger_rag/core/config.py#L249-L268) |
| Startup gate | `LEDGER_ENVIRONMENT=production` refuses to start without OIDC, Qdrant, an explicit LLM, HTTPS endpoints and model API keys. It does not require PII screening or auditing. | [`validate_deployment`](../../../services/engine/src/ledger_rag/core/config.py#L475-L534) |
| Outcome | The client accepts an answer only after `done`. It rejects unknown shapes, duplicate answers and events after completion. | [`streamAnswer`](../../../services/web/src/api.ts#L71-L174) |

## Sequence

```mermaid
sequenceDiagram
    autonumber
    participant W as Web workspace
    participant A as Engine API
    participant S as RagService
    participant R as Retriever
    participant G as Chat graph
    participant L as LLM provider
    W->>A: POST /v1/query/stream with bearer token
    A->>A: Authenticate, require reader role, then spend chat quota
    A->>A: Screen question and history for PII (when enabled)
    A->>A: Acquire admission slot (503 when none), then start the deadline
    A->>S: retrieve(query, principal)
    S->>R: Search planned sub-queries with principal filters
    R-->>S: Filtered hits
    S->>S: Re-check tenant, groups and as_of on every hit
    A->>A: Screen evidence for PII and audit its release (when enabled)
    A-->>W: evidence event
    A->>S: generate(query, hits, principal)
    S->>G: run_chat (or run_crag) with citations and tool budget
    loop While the model calls tools and tool rounds remain
        G->>L: Messages and allowlisted tool schemas
        L-->>G: Tool calls
        G->>R: Optional search_evidence with the same principal
    end
    G->>L: Completion without tools when rounds are used up
    L-->>G: Draft answer
    G->>G: Check citations, numbers and truncation
    opt Draft fails, with evidence and time left (at most once)
        G->>L: Structured feedback for a rewrite
        L-->>G: Rewritten answer or tool calls
    end
    G->>G: Validate what may leave
    G-->>S: Content, citations and verification
    S->>S: Screen answer for PII, apply abstention policy, validate Answer
    A->>A: Audit the answer (when enabled)
    A-->>W: answer event, then done event
```

Text equivalent: the API checks identity, checks the role, spends quota, and screens the question.
It then takes a capacity slot and starts a deadline.
`RagService` retrieves filtered evidence and re-checks authorization.
The API screens and audits the evidence, then streams it and runs the chat graph.
The graph may call tools for a bounded number of rounds. It checks the draft, may ask for one rewrite, then validates.
A model that answers without tools skips the forced final completion.
`RagService` screens the answer and applies the abstention policy.
The API audits the answer, then streams it and `done`.
The API also sends `activity` events at stage boundaries. The diagram omits them.

| Step | Component | Condition and action | Data or side effect | Source and test |
|---|---|---|---|---|
| 1 | Web workspace | Sends JSON with `credentials: "omit"` and an abort signal. | None | [api.ts](../../../services/web/src/api.ts#L71-L89) |
| 2 | Engine API | Rejects a missing or invalid token (401) or unreachable JWKS (503). Rejects a missing `reader` role (403). Then spends one token from the principal and the tenant buckets of the request's profile (chat defaults 60 and 600 per minute). Returns 429 when either is empty, or 503 when the limiter has no room for new keys. | Updates in-process token buckets. `FailureAuditGate` writes at most 10 `auth_failure` or `rate_limited` records per event, outcome and principal per 60 s window in each process; unauthenticated callers share one key. It counts the rest and writes them as a `summary` record (`suppressed=N`) when the window ends, on key eviction and at API shutdown | [identity](../../../services/engine/src/ledger_rag/api/app.py#L304-L345), [query_bucket](../../../services/engine/src/ledger_rag/api/app.py#L295-L302), [rate_limits](../../../services/engine/src/ledger_rag/api/app.py#L153-L168), [InMemoryRateLimiter](../../../services/engine/src/ledger_rag/security/ratelimit.py#L123-L251), [FailureAuditGate](../../../services/engine/src/ledger_rag/security/boundary.py#L114-L180), [flush_failures](../../../services/engine/src/ledger_rag/security/boundary.py#L189-L205), [shutdown drain](../../../services/engine/src/ledger_rag/api/app.py#L263-L267); [test_resilience.py](../../../services/engine/tests/integration/test_resilience.py#L128-L169), [rate-limit audit test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L68-L95), [rejected-role test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L491-L534), [suppressed-count test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L537-L558) |
| 3 | Engine API | With PII screening on, `redact` rewrites the question and history, and `block` rejects them (400). A redaction that breaks the request bounds returns 422. Both happen before the stream starts. | Writes a `pii_redaction` audit record with kinds and counts only | [screened](../../../services/engine/src/ledger_rag/api/app.py#L630-L641), [screen_query](../../../services/engine/src/ledger_rag/security/boundary.py#L293-L345); [redact test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L116-L150), [block test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L153-L187) |
| 4 | Engine API | Waits at most 10 ms for one of `LEDGER_MAX_CONCURRENT_QUERIES` slots (default 32), and returns 503 with `Retry-After` before the 200 status when none is free. Starts a deadline of `LEDGER_QUERY_DEADLINE_SECONDS` (default 25). | Holds a semaphore permit until the stream ends | [acquire_slot](../../../services/engine/src/ledger_rag/api/app.py#L357-L374), [default](../../../services/engine/src/ledger_rag/core/config.py#L133-L134), [request_deadline](../../../services/engine/src/ledger_rag/core/retry.py#L81-L86); [stream capacity test](../../../services/engine/tests/integration/test_api_edge.py#L187-L202) |
| 5-6 | RagService | Plans the query, then searches one or more sub-queries. Only `question` and an over-fetch `top_k` change between sub-queries. | Stores the plan in a request-scoped `ContextVar` | [retrieve, _planned_search](../../../services/engine/src/ledger_rag/orchestration/service.py#L98-L158); [planning rules](../../ARCHITECTURE.md#query-planning) |
| 6-7 | Retriever | Qdrant filters by `tenant_id`, `allowed_groups` (or none) and `published_day <= as_of` inside dense and sparse prefetch. It fuses with RRF and drops invalid or out-of-scope points. A search step that finds Qdrant briefly unavailable is repeated within the retry limit and the request deadline (at most one retry for voice). The optional TEI reranker scores bounded candidates and fails on bad output. The opt-in TableBoost wrapper only reorders authorized hits and re-checks them. | Reads Qdrant; calls the embedding and reranker endpoints | [_filter, _search](../../../services/engine/src/ledger_rag/retrieval/qdrant.py#L1232-L1412), [_read](../../../services/engine/src/ledger_rag/retrieval/qdrant.py#L1270-L1284), [RerankingRetriever.search](../../../services/engine/src/ledger_rag/retrieval/reranking.py#L41-L93), [make_retriever](../../../services/engine/src/ledger_rag/retrieval/memory.py#L90-L111) |
| 8 | RagService | Raises an error when any hit fails `authorized()`. | Logs `retrieval_authorization_violation` | [authorized](../../../services/engine/src/ledger_rag/retrieval/memory.py#L14-L19), [service.py](../../../services/engine/src/ledger_rag/orchestration/service.py#L117-L119); [defense-in-depth test](../../../services/engine/tests/integration/test_resilience.py#L30-L40) |
| 9 | Engine API | With response screening on, redacts citation titles, quotes and `source` fields, and the evidence source list. It drops a flagged citation in `block` mode, and an external citation whose source would change. Then it records the release of the remaining document IDs. | Writes a `query` audit record with outcome `evidence_disclosed` | [stream](../../../services/engine/src/ledger_rag/api/app.py#L679-L762), [screen_evidence](../../../services/engine/src/ledger_rag/security/boundary.py#L427-L466), [OutboundScreen.citation](../../../services/engine/src/ledger_rag/security/boundary.py#L363-L383), [audit_evidence](../../../services/engine/src/ledger_rag/security/boundary.py#L469-L494); [block-mode citation test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L416-L435), [citation source test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L457-L474) |
| 10 | Engine API | Sends sources and citations clipped to response bounds. This event is not a final answer. | None | [evidence_event](../../../services/engine/src/ledger_rag/generation/evidence.py#L96-L103), [stream](../../../services/engine/src/ledger_rag/api/app.py#L679-L762) |
| 11-12 | RagService | Rejects unauthorized hits again, then builds a request-scoped graph state. With `LEDGER_CRAG_ENABLED=true` (default false), a chat plan that retrieves runs the bounded CRAG graph instead. | None durable | [generate](../../../services/engine/src/ledger_rag/orchestration/service.py#L160-L281); [CRAG wiring test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L356-L397) |
| 13-17 | Chat graph | Offers `calculator`, `search_evidence` and enabled external tools. Unknown tools and invalid arguments come back as tool errors. `LEDGER_MAX_TOOL_ROUNDS` (default 3) counts rounds, and at most 4 calls run per round. Up to 2 rounds in which every call failed on unusable calculator or unreadable arguments are free. When the rounds are used up, the model is asked once more without tools. `search_evidence` keeps the original principal and `as_of`. With `LEDGER_LLM_FALLBACK_PROVIDER` set, a router moves to the fallback model only for quota, open-circuit, retryable or timeout failures. | Adds at most 12 citations | [model, tools](../../../services/engine/src/ledger_rag/orchestration/chat.py#L218-L350), [execute_tool](../../../services/engine/src/ledger_rag/generation/chat_tools.py#L27-L105), [router policy](../../../services/engine/src/ledger_rag/generation/router.py#L1-L28); [tool round tests](../../../services/engine/tests/unit/test_chat_graph.py#L250-L352), [corrective search test](../../../services/engine/tests/integration/test_resilience.py#L43-L74) |
| 18-22 | Chat graph | Checks the draft for unknown markers, uncited paragraphs, excess length, unsupported numbers and truncation. A failed draft goes back once with a structured diagnostic (`LEDGER_CHAT_MAX_REPAIRS`, default 1) if there is evidence and time. A draft that still fails, or is cut off, is not released. A model that declines (`NO_ANSWER`) yields empty content. | Counts drops in `ledger_citation_validation_failures_total` | [self_verify](../../../services/engine/src/ledger_rag/orchestration/chat.py#L439-L483), [validation](../../../services/engine/src/ledger_rag/orchestration/chat.py#L490-L538), [validate_citations](../../../services/engine/src/ledger_rag/generation/evidence.py#L200-L209), [AnswerVerifier](../../../services/engine/src/ledger_rag/generation/verification.py#L505-L596); [repair test](../../../services/engine/tests/unit/test_chat_graph.py#L626-L657), [second failure test](../../../services/engine/tests/unit/test_chat_graph.py#L660-L676) |
| 23 | RagService | With response screening on, redacts the answer and its citation titles, quotes and sources. It withholds the whole answer in `block` mode, when a calculation operand holds PII, when redaction breaks a bound, or when an external citation's source would change. Then it applies the abstention rules below. An abstention removes content, citations and calculations. | Writes a `pii_redaction` audit record; records Prometheus timings and the abstention count | [_screen_response](../../../services/engine/src/ledger_rag/orchestration/service.py#L320-L370), [generate](../../../services/engine/src/ledger_rag/orchestration/service.py#L160-L232), [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L42-L82), [observe](../../../services/engine/src/ledger_rag/api/app.py#L350-L355) |
| 24 | Engine API | Records the answer before it is sent. | Writes a `query` audit record with outcome `answered` or `abstained` | [audit_query](../../../services/engine/src/ledger_rag/security/boundary.py#L497-L521); [audit chain test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L200-L257) |
| 25 | Engine API | Sends `answer`, then `done`, and releases the slot. | None | [stream](../../../services/engine/src/ledger_rag/api/app.py#L679-L762); [stream contract test](../../../services/engine/tests/integration/test_chat_stream.py#L36-L114) |

## Abstention rules

Rule 1 wins alone. Rules 2 to 6 accumulate reason codes. Any reason produces an abstention.
Default: the validated content becomes the answer.

| Priority | Condition | Result | Side effect | Source |
|---|---|---|---|---|
| 1 | The planner refused confidently, skipped retrieval and found no evidence | Abstain with `out_of_scope`; the graph skips the model | None | [plan node](../../../services/engine/src/ledger_rag/orchestration/chat.py#L184-L209), [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L66-L68) |
| 2 | Validated content is empty: the draft failed, was cut off, the model declined, time ran out for a repair or model check, or the PII screen withheld it | Add `no_validated_answer` | None | [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L70-L71) |
| 3 | `LEDGER_VERIFICATION_MODE=enforce` (default) and a number is unsupported, or the optional verifier scores below its minimum | Add `verification_failed` | None | [_outcome](../../../services/engine/src/ledger_rag/generation/verification.py#L518-L521) |
| 4 | `LEDGER_ABSTAIN_MIN_TOP_SCORE` is set and the top score is lower or absent | Add `retrieval_score_below_threshold` | None | [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L74-L77) |
| 5 | Content exists and citation coverage is below `LEDGER_ABSTAIN_MIN_CITATION_COVERAGE` (default 0) | Add `citation_coverage_below_threshold` | None | [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L78-L79) |
| 6 | `LEDGER_ABSTAIN_MAX_TOOL_ERRORS` is set and tool errors exceed it | Add `tool_errors_above_threshold` | None | [decide](../../../services/engine/src/ledger_rag/generation/abstention.py#L80-L81) |

The thresholds are not calibrated ([abstention.py](../../../services/engine/src/ledger_rag/generation/abstention.py#L1-L12)).

Rule 6 uses a strict comparison, so `LEDGER_ABSTAIN_MAX_TOOL_ERRORS=1` tolerates one tool error and abstains on the second.
The setting accepts 0 ([config.py](../../../services/engine/src/ledger_rag/core/config.py#L197)). A value of 0 abstains on the first tool error ([test](../../../services/engine/tests/unit/test_verification.py#L373-L391)).
No test covers a count equal to a non-zero threshold.

## Failure behavior

| Failure | Observable outcome | Evidence |
|---|---|---|
| Authentication, role or quota | HTTP 401, 403 or 429 before the stream starts; 503 when the limiter is full | [test_resilience.py](../../../services/engine/tests/integration/test_resilience.py#L128-L169), [limiter capacity test](../../../services/engine/tests/unit/test_security_ratelimit.py#L117-L124) |
| Invalid body or a body over 2 MB | HTTP 422 or 413 before the stream starts | [test_query_validation_and_body_limit](../../../services/engine/tests/integration/test_api.py#L96-L109), [RequestMiddleware](../../../services/engine/src/ledger_rag/observability/telemetry.py#L103-L182) |
| PII policy blocks the question, or redaction breaks a bound | HTTP 400 or 422 before the stream starts; the detail never echoes the matched text | [screen_query](../../../services/engine/src/ledger_rag/security/boundary.py#L293-L345), [bounds test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L587-L595) |
| No admission slot within 10 ms | HTTP 503 with `Retry-After` and no event stream; `/v1/query` also returns 503 | [capacity test](../../../services/engine/tests/integration/test_api_edge.py#L187-L202) |
| Deadline exceeded | `error` event with code `deadline`; the model call is cancelled; `/v1/query` returns 504. A repair or model check that runs out of time inside the graph abstains instead | [stream deadline test](../../../services/engine/tests/integration/test_chat_stream.py#L345-L364), [test_deadline_releases_capacity](../../../services/engine/tests/integration/test_resilience.py#L112-L125), [repair timeout test](../../../services/engine/tests/unit/test_chat_graph.py#L727-L745) |
| Retriever, reranker, embedding or provider failure (after any allowed retries) | `error` event without `answer` or `done`; `/v1/query` returns 502 or 503 for a classified failure, else 500 | [stream failure test](../../../services/engine/tests/integration/test_chat_stream.py#L180-L220), [classify](../../../services/engine/src/ledger_rag/api/errors.py#L29-L49), [provider failure test](../../../services/engine/tests/integration/test_api_edge.py#L128-L152) |
| Every configured LLM route is skipped or fails | One sanitized provider error; the router never returns degraded output | [router policy](../../../services/engine/src/ledger_rag/generation/router.py#L1-L28) |
| Audit write fails | `error` event with code `audit_unavailable`; no `evidence`, `answer` or `done` when the evidence record fails; `/v1/query` returns 500 `Audit log unavailable` | [dependency_failure](../../../services/engine/src/ledger_rag/api/app.py#L381-L393), [fail-closed test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L271-L303) |
| Retriever returns unauthorized evidence | Error before generation; no evidence reaches the model | [service.py](../../../services/engine/src/ledger_rag/orchestration/service.py#L117-L119), [corrective search test](../../../services/engine/tests/integration/test_chat_stream.py#L223-L254) |
| Client disconnects | The producer task and graph are cancelled; the slot is released | [buffered_events](../../../services/engine/src/ledger_rag/api/streaming.py#L8-L33), [disconnect test](../../../services/engine/tests/integration/test_chat_stream.py#L272-L342) |
| Planner rewrite, decision or decomposition endpoint fails | Falls back to a deterministic step and logs a fixed event; a failed sub-query search still fails retrieval | [planning fallbacks](../../ARCHITECTURE.md#query-planning) |
| Optional groundedness verifier fails | Keeps the deterministic result and records `verifier_unavailable` | [verify_model](../../../services/engine/src/ledger_rag/generation/verification.py#L542-L592) |

Error responses and events carry sanitized text. The `error` event is `{code, detail, request_id, retry_after?}`, with a closed `code` list in [classify](../../../services/engine/src/ledger_rag/api/errors.py#L29-L49).
Logs carry exception class names, not prompts, documents or credentials.

A capacity rejection is a real 503, so the workspace shows its capacity message. A deadline failure happens after the 200 status; the workspace picks its message from the `error` code ([STREAM_FAILURES](../../../services/web/src/api.ts#L14-L21), [HTTP messages](../../../services/web/src/api.ts#L90-L104)).
`upstream_error` and `internal` show the generic run-failure message.
The workspace has no specific message for a PII rejection (400). It shows its generic HTTP-status message.

## State, retries and duplicates

- Without `LEDGER_AUDIT_LOG_PATH`, the query path makes no durable writes. It reads Qdrant and calls model endpoints.
- With it, the API appends hash-chained JSONL audit records: evidence release, answer, PII findings and rejections ([audit.py](../../../services/engine/src/ledger_rag/observability/audit.py#L1-L30)).
- A principal subject, tenant or role that is not a plain audit token, such as an email-shaped `sub`, is recorded as a pseudonym. It is an `hmac-` digest when `LEDGER_AUDIT_HMAC_KEY` is set, else a `sha256-` digest ([pseudonymize_identifier](../../../services/engine/src/ledger_rag/observability/audit.py#L126-L139), [AuditLogger.record](../../../services/engine/src/ledger_rag/observability/audit.py#L424-L485); [pseudonym test](../../../services/engine/tests/integration/test_enterprise_wiring.py#L561-L584)).
- In-process state: token buckets, the failure-audit gate, the chat and voice semaphores, the plan `ContextVar`, Prometheus metrics and, with a fallback LLM, the router's quota ledgers and breakers.
- Upstream retries, including those of Qdrant searches, run only inside the request deadline ([request_deadline](../../../services/engine/src/ledger_rag/core/retry.py#L81-L86), [call_with_retries](../../../services/engine/src/ledger_rag/core/retry.py#L148-L174); [search retry tests](../../../services/engine/tests/unit/test_qdrant_store.py#L1081-L1112)).
- The engine has no idempotency key. A retried request runs the whole pipeline again and writes new audit records.
- The rate limiter, slots and router state are per process. Shared quotas are a release gate for replicas ([ARCHITECTURE.md](../../ARCHITECTURE.md#6-release-and-scaling-constraints)).

## Observability and recovery

- `RequestMiddleware` sets an `X-Request-ID` header and, after admission, `X-RateLimit-*` headers. The `answer` and `error` payloads repeat the ID.
- Spans: `rag.plan`, `rag.generate`, `rag.chat.plan`, `rag.chat.model`, `rag.chat.tools`, `rag.chat.self_verify`, `rag.chat.validation` and `rag.verifier`.
- Metrics: retrieval and generation timings and abstentions by profile, reranker latency, citation-validation drops by reason, rejected Qdrant points by reason, and `ledger_stream_outcomes_total` by outcome.
- Audit: `verify_audit_file` checks the hash chain ([audit.py](../../../services/engine/src/ledger_rag/observability/audit.py#L690)).
- Recovery: see [health, capacity and failure handling](../../OPERATIONS.md#health-capacity-and-failure-handling).

## Voice profile differences

The voice profile shares this path with these changes ([retrieve](../../../services/engine/src/ledger_rag/orchestration/service.py#L98-L122), [generate](../../../services/engine/src/ledger_rag/orchestration/service.py#L160-L281)):
`top_k` is at most 3, history is rejected, the reranker is bypassed, and no graph, CRAG, tools, repair or model verifier run.
TableBoost skips voice unless `LEDGER_TABLE_BOOST_APPLY_TO_VOICE=true`.
The planner skips LLM rewrite and decomposition. The deadline allows at most one upstream retry.
A `profile=voice` request to these REST routes spends the voice bucket and takes one of `LEDGER_MAX_CONCURRENT_VOICE_QUERIES` slots (default 8) when its principal has the `voice` role. Without the role it uses the chat bucket and slots. The in-process voice gateway also spends the voice bucket, after its `reader` check ([_authenticate](../../../services/engine/src/ledger_rag/voice/transport.py#L103-L144)).

## Evidence and gaps

- **Implementation observed** in the linked source.
- **Test evidence:** the linked integration modules, `test_mcp_adapter.py` and `test_enterprise_wiring.py` passed locally with fake providers and the memory retriever. `test_stream_deadline_cancels_model_and_returns_error` failed once in a combined run and passed on rerun.
- **Not exercised:** a real IdP, Qdrant, embedding endpoint, reranker, LLM, fallback LLM or shared audit storage on this path.
- **Unknown:** production latency, the deployed topology and the owner of this path.

## Related pages

- Next: [deployable units](../containers.md) and the [streaming decision](../../adr/0009-validated-answer-streaming.md).
- Contract: [SSE wire contract](../../CHAT_API.md#sse-wire-contract).
