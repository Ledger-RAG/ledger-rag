# ADR 0009: Stream lifecycle events and one validated answer, not model tokens

- Status: accepted, as recorded in [project instructions](../../AGENTS.md). No separate approval record exists
- Date: unknown. Commit `ff349fc` (2026-10-31) is the earliest recorded statement found
- Evidence basis: recorded intent for the choice and its main reason. The option comparison is a present-day analysis

## Context

Chat and voice share one engine. The engine validates citations and numbers only on a complete draft.
Voice must not speak unvalidated model output ([AGENTS.md](../../AGENTS.md)).
Clients still need progress signals while retrieval, tools and validation run.

## Decision

`POST /v1/query/stream` sends `activity` and `evidence` events, then one validated `answer`, then `done`.
It never forwards raw model tokens or private reasoning.
A failure after the stream starts sends `error` and no `answer` or `done`.
The `error` event carries `code`, `detail`, `request_id` and, for some codes, `retry_after` ([models.py](../../services/engine/src/ledger_rag/core/models.py#L517-L525), [error codes](../../services/engine/src/ledger_rag/api/errors.py#L29-L51)).
When no capacity slot is free, the request gets HTTP 503 instead of a stream ([app.py](../../services/engine/src/ledger_rag/api/app.py#L357-L365)).

## Rationale

The README records the reason: streaming the complete validated answer avoids speaking an answer before the citation gate ([README](../../README.md#what-actually-runs)).
The same rule keeps chat and voice on one validation path.

## Options

| Option | Benefits | Costs and risks | Evidence | Outcome |
|---|---|---|---|---|
| Activity and evidence events, then one validated answer | Nothing unvalidated reaches a client or speaker | The client waits for the full draft and validation | [app.py](../../services/engine/src/ledger_rag/api/app.py#L679-L762), [CHAT_API.md](../CHAT_API.md#sse-wire-contract) | Selected |
| Raw model token streaming | Lowest time to first visible text | Clients would show or speak text that may later abstain | [AGENTS.md](../../AGENTS.md), [README](../../README.md#what-actually-runs) | Rejected by recorded intent |
| Validated-sentence streaming as an additive event | Voice could start speech on the first validated sentence | Needs per-sentence validation as a stable contract | [ADR 0006](0006-voice-channel-service.md) | Proposed follow-up; not evaluated |

## Consequences

- Clients accept an answer only after `done` ([api.ts](../../services/web/src/api.ts#L71-L174)).
- Time to first answer text includes generation and validation. No latency measurement for this path was found.
- A draft that fails verification may be rewritten once, so a client can see a second `generation` started/completed pair ([chat.py](../../services/engine/src/ledger_rag/orchestration/chat.py#L456-L462)).
- `ledger_stream_outcomes_total` counts finished streams by outcome ([telemetry.py](../../services/engine/src/ledger_rag/observability/telemetry.py#L56-L61)).
- An abstention never shows a rejected draft ([service.py](../../services/engine/src/ledger_rag/orchestration/service.py#L201-L206)).
- With auditing on, the API records the evidence release and the answer before it sends each event. A failed write sends `error` instead ([app.py](../../services/engine/src/ledger_rag/api/app.py#L709-L739)).

## Reversal cost

Token streaming would need a new event type and client changes in the web workspace and voice service.
It would also need a rule for retracting text that later fails validation.
The contract fixtures in [contracts](../../contracts/README.md) would change.

## Validation

The [stream contract tests](../../services/engine/tests/integration/test_chat_stream.py#L36-L114) pass locally with fake providers.
User-perceived latency is unmeasured.

## Revisit when

- Measured time to first answer text exceeds a stated chat or voice target.
- The engine exposes a stable per-sentence validation result.

## Links

- Implementation: [stream route](../../services/engine/src/ledger_rag/api/app.py#L679-L762).
- Journey: [chat query](../architecture/runtime/chat-query-stream.md).
