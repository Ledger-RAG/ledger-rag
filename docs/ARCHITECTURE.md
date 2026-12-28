# Architecture

Ledger is an evidence-first financial-disclosure backend shared by chat and
voice. The design optimizes correctness, isolation, latency and operating cost,
not the number of frameworks.

**Implemented** means code exists, not that a cloud deployment or SLO has been
validated. [Validation](VALIDATION.md) records measured evidence.
[Architecture choices](research/2026-10-31-decisions.md#architecture-choice-review)
compare alternatives and define when to revisit them.
The [architecture handbook](architecture/index.md) traces priority journeys step by step
with source and test links, and lists coverage gaps.

## 1. Current system boundaries

```mermaid
flowchart TB
    Chat["React research workspace: HTTP / SSE"] --> Auth
    MCPClient["MCP client: Streamable HTTP"] --> Auth
    Caller["PCM / Twilio media: WebSocket"] --> Auth
    subgraph API["Single API deployment: modular monolith"]
        Auth["Identity, roles and admission limits"] --> Voice["Voice gateway"]
        Auth --> RAG["RAG service"]
        Auth --> MCP["Opt-in read-only MCP adapter"]
        MCP --> RAG
        Voice --> RAG
        RAG --> Retrieve["Authorized retrieval"]
        RAG --> Validate["Citation validation / abstention"]
        Auth --> Admin["Small admin document writes"]
    end
    Voice --> Speech["External STT / TTS"]
    RAG --> LLM["OpenAI / Anthropic-compatible provider"]
    RAG --> External["Opt-in SEC / FRED evidence: chat only"]
    MCP --> External
    Retrieve --> Embed["Query embedding endpoint"]
    Retrieve --> Qdrant[("Persistent Qdrant")]
    Retrieve --> Rerank["Optional TEI reranker: chat only"]
    Admin --> Qdrant
    Operator["Authorized batch submitter"] --> Modal["Modal job: chunk + GPU embed + upload"]
    Modal --> Qdrant
    Validate --> Chat
    Validate --> Voice
```

These are implemented code paths, **not a diagram of an already deployed cloud
service**. Memory retrieval and an extractive provider remain the keyless local
demo. Production configuration requires persistent Qdrant and an explicit LLM.

The synchronous request path stays in one API process. GPU indexing is an
independently scheduled batch workload; speech/model endpoints and Qdrant are
external dependencies, not a requirement to split every domain into microservices.
Postgres, Valkey, a durable job orchestrator and GraphQL are **not deployed parts
of this topology**.

Pinned Qwen serving and FinQA dev answer-harness measurements now exist on
attached ephemeral Modal H100 Apps, with observed shutdown and bounded admission.
They do not validate a production warm tier, the authenticated chat pipeline,
quantized trained-model parity or real IVR latency. See
[measured evaluation and operating limits](EVALUATION.md#measured-selected-full-dev-arms-2026-11-01).

The [browser workspace](CHAT_WORKSPACE.md) is a static React/TypeScript client,
not another application-server tier. Chat generation now uses a request-scoped
LangGraph with explicit plan, model, bounded-tool, self-verify and validation
nodes; corrective retrieval (CRAG) adds grade and refine nodes in front of the
same answer nodes ([chat.py](../services/engine/src/ledger_rag/orchestration/chat.py#L1-L22)).
The graph has no shared conversation cache or durable checkpointer. Optional
bounded history is untrusted context, not evidence or authority; voice rejects
nonempty history and retains its direct fast path.

**Important exception:** `POST /v1/documents` remains a synchronous, authorized
small-write path sharing the API's chat admission capacity, bounded by
`LEDGER_INGEST_DEADLINE_SECONDS`. Writes run one at a time per process and
searches do not wait for them; a document being replaced is briefly hidden. A
write that has started finishes even if its request is cancelled, so a 504 does
not mean nothing was written. It is not a durable asynchronous ingestion API; use
[Modal ingestion](INGESTION.md) for bulk builds. The admin-only
`PATCH /v1/documents/{id}/acl` and `DELETE /v1/documents/{id}` share the same
admission slots and write lock; they change or erase one tenant document without
re-embedding ([ingest](../services/engine/src/ledger_rag/api/app.py#L430-L452),
[ACL update](../services/engine/src/ledger_rag/api/app.py#L573-L605),
[delete](../services/engine/src/ledger_rag/api/app.py#L607-L628)).
With auditing on, each of these routes writes a `pending` audit record before it
changes the index and the outcome after it, so an audit outage changes nothing
([record_mutation](../services/engine/src/ledger_rag/api/app.py#L486-L507)).
With PII screening on, ingestion redacts or rejects document titles, text and
sources before chunking ([screen_documents](../services/engine/src/ledger_rag/api/app.py#L509-L567)).
The ingest route chunks with the served `LEDGER_CHUNK_PROFILE`, so API writes
match the collection's index identity. A v3 collection returns 409, because only
the corpus pipeline produces its cached summaries
([api_chunks](../services/engine/src/ledger_rag/api/app.py#L83-L93)).
Development seed loading uses the same profile and fails startup under v3
([seed load](../services/engine/src/ledger_rag/api/app.py#L202-L220)).

### Module boundaries

Four import-linter contracts guard the module graph, with indirect imports
included:

- **Adapters stay at the edge.** Core, security, observability, retrieval,
  ingestion, generation, orchestration, planning, reasoning, external, corpus,
  evaluation and training modules never import the `api`, `mcp_adapter` or
  `voice` adapters.
- **Offline code stays out of the serving path.** The API, MCP and voice
  adapters plus core serving modules never import `evaluation`, `training` or
  `corpus` code.
- **Compute jobs never import the HTTP layer.** Modal jobs in `compute` never
  import `api`, `mcp_adapter` or `voice`.
- **The voice service is an engine client.** `ledger_voice` never imports
  `ledger_rag`; it reaches the engine only over its public HTTP API.

CI enforces these rules once per run, in the Python 3.12 quality job, with
import-linter ([`uv run --frozen lint-imports`](../.github/workflows/ci.yml#L140-L142));
the contracts live in `[tool.importlinter]` in
[pyproject.toml](../pyproject.toml#L44-L112).

## 2. Query execution and evidence boundary

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API
    participant RAG
    participant Search as Embedding / Qdrant
    participant Rank as TEI reranker
    participant LLM
    Client->>API: Query and bearer identity
    API->>API: Verify identity, role, quota and deadline, optional PII screen
    API->>RAG: Query with authenticated principal
    RAG->>Search: Dense + lexical candidates with tenant / ACL / date filters
    Search-->>RAG: Authorized evidence
    alt Chat with reranking enabled
        RAG->>Rank: Bounded authorized candidates
        Rank-->>RAG: Ranked evidence
    else Voice
        Note over RAG: At most 3 initial chunks, no reranker or tools
    end
    opt SSE transport
        API-->>Client: Evidence event, not a final answer
    end
    Note over API,Client: Safe activity events describe actual stages, never private reasoning
    opt Question asks for a figure or a calculation
        RAG->>LLM: Page of evidence, 3 samples in chat, 1 in voice
        LLM-->>RAG: One expression per sample
        RAG->>RAG: Bind numbers to cited spans, execute, vote, write the sentence
        Note over RAG: With a valid program, go to validation. Otherwise continue below
    end
    RAG->>LLM: Instructions plus untrusted evidence
    opt Chat requests tools
        loop Up to LEDGER_MAX_TOOL_ROUNDS rounds, at most 4 calls each
            LLM-->>RAG: Calculator or search_evidence call
            RAG->>RAG: Validate arguments and bounds
            opt Evidence search requested
                RAG->>Search: Preserve original principal and publication cutoff
                Search-->>RAG: Additional authorized evidence
            end
            RAG->>LLM: Bounded tool result
        end
    end
    LLM-->>RAG: Complete response
    opt Chat draft fails citation, number or truncation checks, with evidence and time left
        RAG->>LLM: Draft plus structured diagnostic (one repair at most)
        LLM-->>RAG: Rewritten response
    end
    RAG->>RAG: Validate references and apply abstention rules
    RAG-->>API: Answer or explicit abstention
    API-->>Client: Final answer, SSE also emits done
```

The diagram abbreviates the optional reranker wrapper around retrieval. Tool
searches go through that same configured retrieval path; they do not bypass
authorization. Failures return sanitized errors rather than silent provider or
index fallbacks. When the tool rounds are used up, the model is asked once more
without tools; rounds where the calculator only reported unusable arguments are
free, up to two. SSE failures emit `error`, not a success-shaped final answer.
The UI accepts an answer only after `done`, validates event shapes, bounds memory
and cancels abandoned requests. See [the wire contract](CHAT_API.md).

Citation validation checks references and required citation structure, then
numeric provenance: each number in a sentence must match that sentence's cited
evidence or a program result bound to those citations. The calculator is an
evidence-bound program: operands are exact cited spans, earlier steps or small
constants, so the model cannot type its own inputs. The
[numeric route](CHAT_API.md#calculated-answers), shared by chat and voice, binds a program the
model wrote to the same calculator and composes the sentence in code. This still does **not** prove
semantic entailment or that the model chose the right operands; the optional
LettuceDetect verifier is an unmeasured, chat-only signal, and the abstention
thresholds are uncalibrated. See [grounded calculation](CHAT_API.md#grounded-calculation-and-verification).

Sources: [API](../services/engine/src/ledger_rag/api/app.py),
[RAG service](../services/engine/src/ledger_rag/orchestration/service.py),
[reranking](../services/engine/src/ledger_rag/retrieval/reranking.py).

**Boundary controls on this path.** Each is per process; the rate limiter is always
on and the others are off by default.

- *Quotas:* a request must hold the route's role before it spends one principal and
  one tenant token-bucket token, so a caller without the role cannot drain the bucket.
  REST and SSE queries with `profile=voice` and the in-process voice gateway use the
  `voice` bucket; other queries and MCP use `chat`; admin routes use `admin`. Voice-profile
  REST and SSE queries also have their own capacity slots
  ([ratelimit.py](../services/engine/src/ledger_rag/security/ratelimit.py), [identity](../services/engine/src/ledger_rag/api/app.py#L304-L345)).
- *PII:* deterministic regex and checksum detectors screen the question and history
  on the way in, and the SSE evidence, MCP citations and the final answer on the way
  out. Citation screening covers title, quote and `source`; an external citation
  whose source would change is withheld. `block` rejects input and withholds output;
  a withheld answer is an ordinary
  abstention ([OutboundScreen.citation](../services/engine/src/ledger_rag/security/boundary.py#L363-L383),
  [_screen_response](../services/engine/src/ledger_rag/orchestration/service.py#L320-L370)).
- *Audit:* a hash-chained JSONL log records the evidence release before the SSE
  `evidence` event and each answer before it is sent. A failed write releases
  nothing ([audit.py](../services/engine/src/ledger_rag/observability/audit.py)).
  Principal identifiers that are not plain tokens become `hmac-` pseudonyms with the
  audit HMAC key, else `sha256-` ([pseudonymize_identifier](../services/engine/src/ledger_rag/observability/audit.py#L126-L139)).
  `FailureAuditGate` bounds 401, 403 and 429 records and writes the remainder as
  `summary` counts ([FailureAuditGate](../services/engine/src/ledger_rag/security/boundary.py#L114-L180)).
- *LLM failover:* with `LEDGER_LLM_FALLBACK_PROVIDER`, a router moves to the fallback
  only for local quota exhaustion, an open breaker, a retryable upstream error or a
  provider that used up its share of the request deadline.
  Authentication, bad-request and invalid-response errors are not failed over, and
  `Answer.model` names the model that served ([router.py](../services/engine/src/ledger_rag/generation/router.py#L1-L22)).
- *CRAG:* with `LEDGER_CRAG_ENABLED`, a chat plan that retrieves first runs bounded
  evidence grading and query refinement, then the same answer nodes as default chat,
  over the same authorized retrieval. Insufficient evidence abstains by default. Voice
  never enters it. Its coverage threshold is uncalibrated
  ([crag.py](../services/engine/src/ledger_rag/orchestration/crag.py#L1-L25)).

### Query planning

`RagService.retrieve` plans each request before searching
([planning package](../services/engine/src/ledger_rag/planning/)). The chat graph's `plan` node
at `START` reuses that plan (it is matched to the request by a hash, so it never
re-runs remote calls) and records only enum, boolean, count, confidence and
elapsed-time span attributes, never query text, history or rewrites
([plan node](../services/engine/src/ledger_rag/orchestration/chat.py#L184-L209),
[attributes](../services/engine/src/ledger_rag/planning/planner.py#L56-L73)). Set
`LEDGER_PLANNER_ENABLED=false` to restore single-query retrieval exactly.

```mermaid
flowchart TD
    Q[Question + optional chat history] --> A["Deterministic analysis<br/>ticker/alias gazetteer, FY/quarter,<br/>metric lexicon, operation"]
    A --> F{Chat follow-up and<br/>not self-contained?}
    F -- no --> D{"DecisionEngine<br/>heuristic or Laya"}
    F -- yes --> C["Carry structured company/metric/year<br/>from screened history"]
    C --> D
    C --> R["Standalone retrieval query<br/>LLM rewrite (chat) or entity carry-over"]
    R -. "retrieval text only" .-> S
    D -- "refuse_out_of_scope<br/>(confident)" --> X["No retrieval; graph skips the model<br/>and abstains"]
    D -- "retrieve / clarify / direct_answer" --> S{Multi-entity, multi-period<br/>or calculation?}
    S -- no --> One[One search with the principal's filters]
    S -- yes --> Many["≤4 template sub-queries (voice ≤2),<br/>bounded concurrent searches"]
    Many --> RRF[RRF fuse, dedupe by chunk ID]
    One --> P["Soft preference: named company,<br/>then report year (stable reorder)"]
    RRF --> P
    P --> Z["Truncate to top_k (voice ≤3),<br/>re-check authorized() for every hit"]
```

Routes other than a confident refusal still retrieve: `clarify` and
`direct_answer` are recorded for observability but do not suppress evidence,
because a wrong skip costs more than one search. Only `question` and an
over-fetch `top_k` (chat, ≤10) change between sub-queries; tenant, groups,
`as_of` and profile come from the request and principal. The optional
`LEDGER_PLANNER_HARD_COMPANY_FILTER` only removes `company:` groups the
principal already holds; it can never add access. No `Retriever` protocol change
was needed.

```mermaid
flowchart LR
    subgraph Rewrite["Rewrite (chat only)"]
        L1["LLM rewrite<br/>≤1.5 s, one line, ≤400 chars"] -- "timeout / error /<br/>invalid output" --> L2["Entity carry-over<br/>from user turns"]
        L2 -- "no entities" --> L3["Concatenate newest safe<br/>user turn"]
        L3 -- "nothing safe" --> L4[Original question]
    end
    subgraph Decide["Decision"]
        D1["Laya on Modal GPU<br/>chat ≤400 ms, voice ≤150 ms"] -- "timeout / HTTP error /<br/>bad payload / low confidence" --> D2[HeuristicDecisionEngine]
    end
    subgraph Decompose["Decomposition"]
        T1["Deterministic templates"] -- "single query and<br/>LLM decomposition enabled" --> T2["Optional LLM sub-queries<br/>(year-validated)"]
        T2 -- "failure" --> T1
    end
```

Every fallback logs a fixed `rewrite_fallback`, `decision_fallback` or
`decompose_fallback` event with an exception class only. Index failures are not
masked: any failed sub-query search fails retrieval, as before.

**Safety rules.** History is serialized as JSON data under an instruction to
ignore embedded commands. A rewrite is rejected if it contains URLs, markup,
injection phrases, tenant/ACL/`as_of` words or citation markers, drops a year
the question asked about, or adds a year that appears in neither the question
nor history, and it may not echo injection or advice text unless the current
question contains it. Routing (heuristic and Laya) sees only the *current*
question plus structured carried-over entities, never raw history or the
rewrite, so a refused earlier turn ("Should I buy Apple stock?") cannot cause a
later in-scope follow-up to be refused. Only the newest user turn may be
concatenated, and only if it passes the same injection/advice screen;
otherwise only its structured entities carry over. Heuristic
refusals (prompt injection, investment advice, clearly off-topic) cannot be
overridden by the model, and the model cannot refuse or answer directly when the
query contains a recognised metric, year or company.

**Gazetteer.** FinQA documents carry the ticker and report year in the ID
(`ADI/2009/page_49.pdf`), title (`ADI annual report 2009, page 49`) and ACL group
(`company:ADI`). The planner recognises tickers from the caller's `company:`
groups, an optional `LEDGER_PLANNER_GAZETTEER_PATH` JSON file
(`{"ADI": ["analog devices"]}`) and `Gazetteer.from_corpus(...)`. Bare
uppercase words are not treated as tickers unless known. Build the file from
the FinQA corpus (optionally merging curated aliases for tickers present in it)
with `uv run --frozen python scripts/build_gazetteer.py --finqa data/finqa --output data/gazetteer.json`
(`--documents` accepts normalized Document JSONL; `--aliases` a JSON alias map).
Two-digit fiscal years (`FY99`, `FY'05`, `fiscal 19`) pivot like four-digit
years: 50–99 → 19xx, 00–49 → 20xx.

**Laya decision tier.** [`compute/decisions.py`](../compute/decisions.py) serves
the Apache-2.0 [Laya](https://huggingface.co/convaiinnovations/laya) `Router`
(`laya==0.4.19`, English ModernBERT checkpoint pinned to Hub revision
`7b928d828b7b0e022f929d9bd2e44165aa270148`) on an L4/T4 behind the `ledger-tei`
bearer key, with a fixed server-side question schema. It is used only for short
routing and turn decisions, never for evidence gating (512-token input). It is
opt-in: `LEDGER_DECISION_BACKEND=laya`, `LEDGER_DECISION_URL`,
`LEDGER_DECISION_API_KEY`. Deploy with
`LEDGER_DECISIONS_MIN_CONTAINERS=1 uv run --locked --group compute modal deploy compute/decisions.py`
for warm voice latency (the default of 0 scales to zero and accepts cold starts,
which fall back to heuristics).

Measured on 2026-10-31 by `modal run compute/decisions.py` (ephemeral app,
warm container on the `["L4", "T4"]` GPU preference list, 50 representative
FinQA-style queries sent sequentially from a CPU Modal function):

| Metric | p50 | p95 | max |
|---|---:|---:|---:|
| Model forward (`model_ms`) | 36.7 ms | 38.7 ms | 39.5 ms |
| HTTPS round trip | 75.7 ms | 83.5 ms | 84.7 ms |

An unauthenticated request returned 401. Round trips from outside Modal add
network latency, so measure from the API host before relying on the voice
budget. Zero-shot routing was mixed: it labelled the elliptical "What about
2010?" as out of scope and "Should I buy Apple stock now?" as a direct answer.
That is why heuristic refusals take precedence and entity-bearing queries cannot
be refused by the model. Treat Laya as an experiment until it is evaluated on
labelled routing data. The paid Jev API is not integrated.

## 3. Retrieval and index contracts

| Boundary | Current behavior | Limitation / release condition |
|---|---|---|
| Chunking | Default v1 preserves paragraphs and tables and embeds title plus text; v2 adds deterministic filing/section/caption context and linearized tables; v3 adds cached LLM summaries | Profiles change index identity, not an in-place serving switch; v3 requires a summary version and fails on missing summaries; late chunking and visual table encoders remain experiments |
| Identity | Production chunker hashes tenant/document/ordinal/content; Qdrant uses deterministic UUIDs and ownership checks | Generic chunk callers must still obey the ownership contract |
| Hybrid retrieval | Dense cosine plus hashed lexical sparse vectors, fused with RRF | Fixed reference length 256 and hashed terms are a BM25 approximation, not exact corpus-wide BM25; Qdrant applies native IDF ([ADR 0001](adr/0001-native-bm25.md)) |
| Permissions | Tenant, group ACL and publication-day filters apply before ranking, with post-retrieval checks | `as_of` is disclosure publication date, not fiscal year |
| Index compatibility | Legacy schema 2 binds embeddings to model/dimensions/rendering, not the endpoint address; opt-in schema 3 uses explicit embedding-space identity; chunk profile, rendering and summary version are checked before use | A logical ID is not proof of served weights; validate the pinned query model and precision; readiness never repairs incompatible metadata |
| Reranking | Default optional TEI cross-encoder has bounded candidates and bypasses voice; an explicit Qwen/vLLM adapter supports per-profile endpoints but is not the default factory | Measure quality/latency tradeoff before changing the voice path; an extra network hop is not free |
| Table-aware reordering | Opt-in `LEDGER_TABLE_BOOST_ENABLED` wraps the retriever outermost and reorders authorized hits by period, scale, row and column signals; it keeps each hit's score and skips voice by default ([table_boost.py](../services/engine/src/ledger_rag/retrieval/table_boost.py#L1-L28)) | Heuristic weights are a proposal until a dev ablation measures them; reordering can lower the top score that abstention reads |
| Compression | Optional scalar, binary or TurboQuant (8, 4, 2 or 1 bit) vector quantization with dense rescoring; `none` bypasses it. TurboQuant needs Qdrant 1.18, its 8-bit form 1.20 ([modes](../services/engine/src/ledger_rag/core/config.py#L50-L52), [quantization_config](../services/engine/src/ledger_rag/retrieval/ann.py#L209-L228)) | Distinct from CPU INT8 model inference; neither has demonstrated corpus-wide uplift here |
| ANN profiles | Opt-in `LEDGER_QDRANT_ANN_STRATEGY` selects exact, HNSW or quantized dense-index settings with tenant-partitioned graphs; the effective HNSW settings join the collection identity, and `legacy` refuses an ANN-provisioned collection ([ann.py](../services/engine/src/ledger_rag/retrieval/ann.py#L1-L28), [legacy refusal test](../services/engine/tests/unit/test_qdrant_store.py#L1027-L1035)) | A strategy owns quantization; changing it needs a new collection. No profile has measured recall or latency here |
| Hierarchical chunking | A parent-child chunker for filings with parent expansion exists as a library ([hierarchical.py](../services/engine/src/ledger_rag/ingestion/hierarchical.py#L1-L37)) | Not wired into the corpus pipeline or serving; it needs its own index identity and migration |
| Bulk builds | One Modal GPU container writes a new collection, creates filter indexes and verifies counts before committing a manifest. The local corpus CLI also builds incrementally from a base build and can gate promotion on a golden set ([ADR 0007](adr/0007-corpus-pipeline.md)) | No automatic resume, online cutover, distributed write lock or production release; the Modal job passes no base build or golden set, and gate thresholds are uncalibrated |
| Small replacements | Unfinished chunks carry `pending_write`, which every search filters out; the new version is published once all its chunks are counted. Idempotent write steps are retried over short Qdrant outages ([qdrant.py](../services/engine/src/ledger_rag/retrieval/qdrant.py#L7-L40)). An ACL change, delete or other upload that finishes during embedding wins, and the older upload gets 409 | Not transactional: an interrupted write can leave that document hidden until the upload is sent again. Overlap detection across processes is not a distributed lock |

See [ingestion and release boundaries](INGESTION.md),
[Qdrant implementation](../services/engine/src/ledger_rag/retrieval/qdrant.py) and
[chunk-profile decisions](adr/0002-chunk-profiles-and-qwen3-rerankers.md), with
[evaluation methodology](EVALUATION.md). Keep prior indexes for rollback.
Do not share a float16-built space with an INT8 query encoder merely because
their model names match.

## 4. Voice lifecycle

The implemented gateway supports generic PCM and Twilio Media Streams,
OpenAI-compatible STT/TTS, energy VAD, resampling and cancellation. Real carrier
interoperability and mouth-to-ear latency remain unverified.

**Transitional.** [ADR 0006](adr/0006-voice-channel-service.md) moves voice out of
the engine process into a separate `ledger-voice` service. That service calls
`/v1/query` with `profile=voice` as a per-line service principal and builds its
media pipeline on Pipecat with no LLM service. The in-process gateway described
here stays until that service passes the ADR's gates; the ADR records each gate's
status, and the [live gates runbook](VOICE_LIVE_GATES.md) lists the paid runs
that remain. The lifecycle and bounds
below remain requirements either way.

In `ledger-voice`, a speech service that gives up, or speech that never becomes
audible, ends the media stream so that Twilio's next verbs run
([speech failure](../services/voice/src/ledger_voice/app.py#L217-L228)): it dials
`TRANSFER_NUMBER` when one is configured and otherwise says a fixed phrase
([after the stream](../services/voice/src/ledger_voice/app.py#L448-L460)). A caller
who asks for a person is transferred the same way, which needs the number and the
Twilio account credentials; without them the caller is told there is no transfer.
Live carrier behavior of these paths is unverified.

```mermaid
stateDiagram-v2
    [*] --> Listening: Authenticated session
    Listening --> Transcribing: VAD completes an utterance
    Transcribing --> Thinking: Meaningful transcript
    Transcribing --> Listening: Noise or caller interruption
    Thinking --> Speaking: Validated answer or bounded fallback
    Thinking --> Listening: Caller interruption
    Speaking --> Listening: Playback completes
    Speaking --> Listening: Barge-in cancels work and clears playback
    Listening --> [*]: Disconnect
    Transcribing --> [*]: Disconnect cancels work
    Thinking --> [*]: Disconnect cancels work
    Speaking --> [*]: Disconnect cancels work
```

This is the principal lifecycle, not an exhaustive exception transition table.
STT/RAG/TTS work is cancellable; task/permit release and stale-audio prevention
are correctness requirements. Twilio's playback `mark` is different from the
server finishing TTS generation.

- Authenticate before processing media. Twilio's custom-parameter token requires
  a separately implemented signed-webhook minting flow for production.
- Bound frame size, session/utterance length, transcript, generated speech and
  provider deadlines. Reject browser-origin WebSocket requests.
- Streaming TTS does not mean streaming unvalidated LLM tokens. The evidence
  gate precedes speech. The in-process gateway's offer of a human transfer is not an
  implemented call transfer.
- Measure end-of-user-speech to first playable audio, including VAD endpointing,
  cold starts, STT, retrieval, generation, TTS and transport. Stage targets are
  not additive guarantees or measurements.

Sources: [gateway](../services/engine/src/ledger_rag/voice/gateway.py),
[transport](../services/engine/src/ledger_rag/voice/transport.py),
[operating targets](OPERATIONS.md#health-capacity-and-failure-handling).

## 5. Identity, secrets and operations

OIDC signature/issuer/audience/expiry validation and tenant/group claims are
implemented. Demo credentials are dev-only: production settings refuse demo auth
([config.py](../services/engine/src/ledger_rag/core/config.py#L502-L504)). The
[manifest](../config/secrets.toml#L75-L80) delivers the dev demo token locally and
to the dev `modal-voice` target, so the dev voice deployment can call a demo-mode
engine. Postgres RLS is **not** the
authorization system currently running; it is a future control-plane option.

The optional [MCP adapter](MCP.md) exposes read-only query and evidence tools
over Streamable HTTP with protected-resource metadata. Identity and permissions
are server-derived. [External evidence](EXTERNAL_DATA.md) is opt-in, bounded and
tracked separately from retrieved filings; these tools never run on the voice
path or contaminate benchmark runs. Provenance and valid citation markers still
do not establish semantic entailment.

Service settings, secrets included, come from `LEDGER_*` environment variables read
once at startup; the application never reads dotenv or secret files. Values live
in one SOPS + age encrypted store and `ledgerctl` delivers each runtime only the
keys its [manifest](../config/secrets.toml) routes to it ([secrets](SECRETS.md)).
Rotation needs a sync and a controlled restart. Modal platform credentials, the
batch database secret and serving TEI keys are separate credentials with
different consumers; platform tokens never reach a runtime.

The application emits JSON logs, metrics, and HTTP/RAG/rerank/voice spans plus
safe LangGraph model/tool/validation spans. The Collector retains fixed stage,
tool and profile enums, booleans and counts, plus planner confidence scores and
planning time, while excluding configured model strings and free-text input/output
([allowlist](../deploy/observability/otel-collector.yaml#L21-L26)). Its OTLP logs receiver is configured,
but an application-to-Collector log shipper is **not** wired. Grafana, Prometheus,
Tempo and Loki have reference configuration. The observability profile provisions
one starter Grafana dashboard and 17 Prometheus alert rules with unmeasured
thresholds ([alerts](../deploy/observability/alerts/ledger-alerts.yml)); validated
GenAI/Langfuse semantics remain a gap. The optional audit log is a separate,
hash-chained compliance record, not debug telemetry. See the
[operations diagrams](OPERATIONS.md#observability-data-flow), not a hypothetical
complete observability stack.

## 6. Release and scaling constraints

| Before doing this | Required evidence / capability |
|---|---|
| Publish a batch-built collection | Complete manifest, correct model identity, ACL/date fixtures, indexing health, retrieval quality and rollback |
| Serve an exported fine-tune | Float/dev gate plus successful export, target-runtime metrics and query/index parity; `PROMOTED` alone is insufficient |
| Add API replicas or concurrent writers | Durable coordination/reconciliation and shared admission quotas; process-local locks do not become distributed locks |
| Add continuous source updates | Explicit source-of-truth, idempotency, deletion/ACL propagation, checkpoint/retry semantics and audit trail |
| Add GraphQL | A real admin metadata use case with authorization, pagination and query-cost limits; not media or token transport |
| Claim SOTA, accuracy or IVR SLOs | Reproducible real-data/provider/telephony measurements with failure denominators and uncertainty |

These gates are engineering constraints, not an argument to ship every proposed
service immediately. Evidence-backed review priorities and alternative designs
are maintained in the [decision ledger](research/2026-10-31-decisions.md).
