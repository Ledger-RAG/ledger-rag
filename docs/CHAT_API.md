# Chat API and execution activity

The authenticated `reader` endpoints are `POST /v1/query` (one JSON `Answer`)
and `POST /v1/query/stream` (SSE). Both execute the same citation-validated generation path.
There is no conversation/session database, conversation cache, or resume API.
Request bodies are strict: an unknown field (for example a misspelled `as_of`)
returns HTTP 422.

## Request and history

```json
{
  "question": "What was the operating margin?",
  "profile": "chat",
  "top_k": 5,
  "as_of": "2025-12-31",
  "history": [
    {"role": "user", "content": "Tell me about the 2024 disclosure."},
    {"role": "assistant", "content": "Revenue was USD 120 million. [C1]"}
  ]
}
```

- `history` is optional and defaults to `[]`; `null` is not accepted.
  At most **12 messages**, **8,000 characters per content string**, and
  **32,000 content characters total** are accepted. Empty content is allowed.
  Roles are exactly `user` or `assistant`; extra message fields are rejected.
- Nonempty history with `profile: "voice"` is rejected with HTTP 422.
  Voice with omitted/empty history retains its bounded, tool-free fast path
  and existing rerank bypass.
- History is **untrusted context, not evidence or authorization**. It is
  serialized as `conversation_history` inside the single user message, next to
  the current question, profile and evidence
  ([generation_messages](../services/engine/src/ledger_rag/generation/evidence.py#L117-L130)), never
  replayed as system or assistant turns. Historical citation IDs do not establish
  support for the current answer.
- With `LEDGER_PLANNER_ENABLED=true` (default), chat follow-ups that are not
  self-contained are rewritten into a standalone **retrieval** query (see
  [query planning](ARCHITECTURE.md#query-planning)). The rewrite reads only
  history JSON as untrusted data, may not add periods or URLs, and changes only
  the search text; filters still come from the principal. The model still
  receives the original question. Voice and `planner_enabled=false` retrieve with
  the current question only. Chat can request a bounded corrective search. That search changes only the
  question and retains the authenticated principal, ACLs, `as_of`, and `top_k`.
  `as_of` limits **publication date**, not financial reporting period.
- The caller supplies any history on each request. Nothing is saved globally.

Question length, authentication, body limits, deadlines, and concurrency limits
are unchanged. A caller must hold the `reader` role (403) before it spends one
token from its principal and tenant `chat` buckets (429)
([identity](../services/engine/src/ledger_rag/api/app.py#L304-L345)). With PII
screening on, the API redacts the question and history, rejects them with 400
in `block` mode, and returns 422 when redaction would push the request past its
size limits ([screened](../services/engine/src/ledger_rag/api/app.py#L630-L641);
[boundary controls](ARCHITECTURE.md#2-query-execution-and-evidence-boundary)).
Authentication, role, quota, PII and request validation failures occur before the
SSE response and retain ordinary HTTP error statuses. So does capacity: a stream
takes its slot before the headers, and a full service returns HTTP 503
`Service is at capacity` with `Retry-After: 1`
([acquire_slot](../services/engine/src/ledger_rag/api/app.py#L357-L369)).

On `/v1/query`, dependency failures map to fixed statuses and details
([classify](../services/engine/src/ledger_rag/api/errors.py#L29-L49)):

| Failure | Status | SSE `code` |
| --- | --- | --- |
| model rate limited or unavailable | 503, `Retry-After: 5` | `rate_limited`, `upstream_unavailable` |
| other model, corrective-RAG or upstream HTTP error | 502 | `upstream_error` |
| retrieval failure | 503, `Retry-After: 5` | `retrieval_unavailable` |
| concurrent write to the same document (document writes) | 409 | `retrieval_unavailable` |
| query deadline | 504 | `deadline` |
| audit write failure | 500 | `audit_unavailable` |
| anything else | 500 | `internal` |

An invalid upstream response (`ValueError`) returns 502. A `/v1/query` whose
client disconnects is cancelled and logged as 499.

## SSE wire contract

Frames use `event: NAME`, `data: JSON`, and a blank line. Clients must tolerate
arbitrary transport chunk boundaries and ignore event names they do not support.
These are lifecycle events, **not token streaming or private reasoning**.

### `activity` (additive)

```text
event: activity
data: {"stage":"generation","status":"started","label":"Generating answer","kind":"generation"}

```

The public schema is:

```text
{
  stage: "retrieval" | "planning" | "generation" | "tool" | "validation",
  status: "started" | "completed",
  label: <fixed label below>,
  kind: <operation below>,
  tool?: "calculator" | "search_evidence" | "lookup_company_facts" | "lookup_macro_series",
  outcome?: "ok" | "error" | "timeout" | "unavailable",  // completed external lookups only
  plan?: PlanSummary              // completed planning activity only
}
```

| Operation | `kind` | `stage` | Fixed label | Optional `tool` |
| --- | --- | --- | --- | --- |
| retrieval | `retrieval` | `retrieval` | `Retrieving evidence` | absent |
| planning | `planning` | `planning` | `Planning query` | absent |
| generation | `generation` | `generation` | `Generating answer` | absent |
| calculator | `calculator` | `tool` | `Calculating` | `calculator` |
| corrective search | `evidence_search` | `tool` | `Searching evidence` | `search_evidence` |
| SEC filing lookup | `company_facts_lookup` | `tool` | `Looking up SEC filings` | `lookup_company_facts` |
| macro series lookup | `macro_series_lookup` | `tool` | `Looking up macro data` | `lookup_macro_series` |
| rejected tool request | `tool_check` | `tool` | `Checking tool request` | absent |
| citation validation | `citation_validation` | `validation` | `Validating citations` | absent |
| optional model verifier (chat only) | `grounding_verification` | `validation` | `Verifying grounding` | absent |

`kind` identifies the operation. Clients should switch on it, not on `label`, which
is display text. `stage` stays coarse so older clients that only know the five
stages still parse every event. The server rejects any activity whose `kind`
disagrees with its `stage` and `label`.

The completed planning activity carries a client-safe `plan` digest. Its fields are
an explicit allowlist with bounded sizes:

```text
PlanSummary = {
  intent: "lookup" | "compare" | "ratio" | "change" | "percent_change" | "aggregate",
  route: "retrieve" | "direct_answer" | "clarify" | "refuse_out_of_scope",
  subquestion_count: integer,     // full count, 0..64
  subquestions: string[],         // first 4, each at most 200 chars
  companies: string[],            // at most 8, each at most 64 chars
  periods: string[]               // at most 8, each at most 64 chars
}
```

The digest never carries prompts, history, decision or analysis confidences, or
timings.

`started` is emitted on entering the actual operation; `completed` only on
normal exit. There are no simulated steps or artificial delays. An exception,
timeout, or cancellation can leave an operation without `completed`.
Handled calculator errors and rejected tool requests can complete normally:
**completed means the operation finished, not that an answer is correct**.
Likewise, completed citation validation can produce an abstention.
`Verifying grounding` uses stage `validation` so existing stage enums still
parse, and is told apart by `kind: "grounding_verification"`. It only appears
when the optional model verifier is enabled and the deterministic checks already
passed.

Typical ordering is retrieval started/completed, `evidence`, planning
started/completed (chat graph entry; absent when the planner is disabled), generation
started/completed, validation started/completed, `answer`, `done`. Each executed
tool adds its own started/completed pair followed by another model operation.
`search_evidence` contains a nested retrieval lifecycle. Calls beyond the fourth in
one model turn are not executed and create no tool activity. A repair of a failed
draft emits a second generation pair before validation. With no evidence and no search
authority, direct service callers skip generation and only validate abstention.
A confident out-of-scope plan (for example prompt-injection or investment-advice
requests) skips both retrieval and generation and abstains after validation.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as POST /v1/query/stream
    C->>A: question, history, profile chat
    A-->>C: activity retrieval started, completed
    A-->>C: evidence with authorized citation preview
    A-->>C: activity planning started, completed with plan digest
    A-->>C: activity generation started, completed
    loop each executed tool call
        A-->>C: activity calculator or evidence_search started, completed
        A-->>C: activity generation started, completed
    end
    A-->>C: activity citation_validation started, completed
    opt model verifier enabled
        A-->>C: activity grounding_verification started, completed
    end
    A-->>C: answer, validated and bounded
    A-->>C: done
```

Activities contain no questions, history, prompts, tool arguments, tool call IDs,
raw tool results, provider hidden-reasoning fields, or exception messages.
Do not label these records as the model's thoughts or expose LangGraph state.

### `evidence`

```text
{
  request_id: string,
  retrieval_ms: number,
  sources: string[],
  citations: Citation[]
}
```

The first three fields are unchanged; `citations` is additive and contains the
initial authorized retrieval evidence. `sources` and `citations` each hold at most
12 entries. Citation IDs use the same deduplicated
assignment as generation:

```text
Citation = {
  id: string, document_id: string, source: string, title: string,
  published_at: "YYYY-MM-DD", quote: string
}
```

Evidence is a retrieval preview, not an approved answer. Corrective search may
add citations later; the final answer's citations are authoritative for the
answer. Citation quotes are intentionally exposed authorized evidence, unlike
private tool protocol messages.

Before the API sends `evidence`, two optional gates run
([stream](../services/engine/src/ledger_rag/api/app.py#L679-L762)):

- With PII response screening on, the API redacts citation titles, quotes and
  `source` fields and the `sources` list. It drops a citation or source that `block`
  mode flags or that a redaction would push past a bound. It also drops an external
  citation whose source would change
  ([screen_evidence](../services/engine/src/ledger_rag/security/boundary.py#L427-L466)).
- With auditing on, the API records the release of the remaining document IDs
  first. A failed audit write produces `error`, and no `evidence` leaves
  ([audit_evidence](../services/engine/src/ledger_rag/security/boundary.py#L469-L494)).

### `answer`, `done`, `error`

`answer` carries the `Answer` JSON. The first nine fields are unchanged; the last
four are additive, nullable or empty by default, and safe for clients to ignore:

```text
{
  answer: string, citations: Citation[], abstained: boolean,
  profile: "chat" | "voice", retrieval_ms: number, generation_ms: number,
  request_id: string, model: string, tool_calls: integer,
  calculation: Calculation | null,      // last successful program
  calculations: Calculation[],          // every successful program, in order
  verification: Verification | null,
  abstention: AbstentionDecision | null
}

Calculation = {
  steps: Step[], result: string, citation_ids: string[],
  unit: Unit | null                // unit of result: the last step's unit
}
Step = {
  index: integer, op: string, operands: Operand[], result: string,
  kind: "currency" | "amount" | "ratio" | "percent" | "boolean" | null,
  citation_ids: string[],          // this step's own evidence lineage
  evidence_backed: boolean,
  unit: Unit | null
}
Unit = {
  kind: "currency" | "percent" | "ratio" | "count" | "per_share" | "unitless",
  currency: string | null,         // ISO 4217; null when the symbol is ambiguous (C$)
  scale: "thousand" | "million" | "billion" | "trillion" | null,
  display: "amount" | "percent" | "ratio" | "boolean"
}
Operand = {
  kind: "evidence" | "step" | "constant", value: string,
  citation_id: string | null, quote: string | null,   // evidence: exact span
  source_value: string | null, scale: string | null, unit: string | null,
  step: integer | null                                  // step: referenced #n
}
Verification = {
  status: "verified" | "unverified" | "failed" | "skipped",
  mode: "off" | "flag" | "enforce",
  checked_numbers: integer,
  unsupported_numbers: string[],   // answer-text mentions, empty when abstained
  reasons: ("unsupported_numbers" | "verifier_unavailable"
            | "verifier_below_threshold")[],
  verifier: string | null, verifier_score: number | null
}
AbstentionDecision = {
  abstained: boolean, calibrated: false,
  reasons: ("out_of_scope" | "no_validated_answer" | "verification_failed"
            | "retrieval_score_below_threshold"
            | "citation_coverage_below_threshold"
            | "tool_errors_above_threshold")[],
  features: {
    hit_count, top_score, mean_score, citation_coverage, checked_numbers,
    unsupported_number_count, verification_status, verifier_score, tool_calls,
    tool_errors
  }
}
```

Units are derived deterministically by the calculator from the evidence operands,
not guessed by the client. A `percent` value is already multiplied by 100, while a
`ratio` is a fraction. `display` is a rendering hint: a `ratio` shown as `percent`
is multiplied by 100 for display. Reason lists are closed codes and never carry
draft text, prompts or scores.

`abstention.features.unsupported_number_count` replaced the earlier
`abstention.features.unsupported_numbers`, which was a count that shared its name
with the `verification.unsupported_numbers` list. Clients that read the old name
must switch.

Decimal values are strings so they round-trip exactly. No answer is emitted
before citation and numeric verification. Missing, unknown, or paragraph-level
an uncited block produce the existing explicit abstention and empty
citations. So do a `NO_ANSWER` reply or a refusal about the evidence
([declined](../services/engine/src/ledger_rag/generation/evidence.py#L156-L168)), and a truncated
completion. An abstention also clears `answer` and `citations`; `verification`
and `abstention` stay populated so clients and evaluators can see why. `done`
carries `{}` after success, including successful abstention.

`[C1]` is the marker form. `[C1, C2]`, `[c1]`, ranges, linked and full-width
brackets are rewritten to it; `(C1)`, `[1]` and a bare `Sources: C1` line count
under narrower rules ([normalize_markers](../services/engine/src/ledger_rag/generation/citations.py#L105-L124)).
A marker covers its blank-line block. A colon lead-in shares markers with the block
it introduces, and a sources-only line cites the block above. Plain
headings ("Revenue by segment", a company named in the evidence title), scale notes
and a few fixed courtesy phrases need no marker; a heading or closing line that says
anything else is an uncited claim
([blocks](../services/engine/src/ledger_rag/generation/citations.py#L179-L207)).

The server validates every `answer` before sending it:

- An abstained answer carries no citations, calculations or unsupported-number
  mentions, so no draft text or evidence leaks through an abstention.
- Every citation a calculation references (step lineage and operand provenance)
  is present in `citations`.
- With PII response screening on, the service screens the answer text, citation
  titles, quotes and sources, and calculation operands. `redact` rewrites the answer
  and citations, and `verification.unsupported_numbers` keeps only spans still present
  in the redacted answer. `block` mode, an operand with PII, a broken bound or a
  changed external source withholds the whole answer as an abstention
  ([_screen_response](../services/engine/src/ledger_rag/orchestration/service.py#L320-L370)).
- With auditing on, the API records the answer before it sends it. A failed write
  produces `error` instead of `answer` on the stream, and HTTP 500
  `Audit log unavailable` on `/v1/query`
  ([dependency_failure](../services/engine/src/ledger_rag/api/app.py#L381-L388)).
- Sizes are bounded. These are the limits:

| Field | Limit |
| --- | --- |
| `answer`, citation `quote` | 100,000 chars |
| `citations` | 12 |
| citation `source` / `title` | 2,048 / 500 chars |
| `calculations` | 16 |
| `steps` per calculation | 16 |
| `operands` per step | 64 |
| decimal strings | 64 chars |
| `verification.unsupported_numbers` | 64 entries, 200 chars each |
| reason lists | 32 |
| Serialized `answer` or `evidence` JSON | 900,000 UTF-8 bytes in total, including escaping, metadata and calculation traces |

The aggregate JSON bound applies in addition to individual field limits; those
limits cannot all be filled at once. Both Pydantic and zod reject larger payloads.
This leaves framing headroom below the workspace's 1,000,000-character event
limit and 4,000,000-byte stream limit. Oversized server responses produce an
explicit request/stream failure, never a truncated final answer.

Scores are finite (never `NaN` or `Infinity`), and counts and timings are
non-negative. `scripts/dump_contract_fixtures.py` regenerates
`contracts/answers.json` by running the real chat pipeline offline. It also
writes `contracts/contract.schema.json`, the Pydantic JSON Schema that
`services/web/src/contract.test.ts` compares with the zod schemas bound for bound (types,
lengths, item counts, ranges and patterns). Check for stale fixtures with
`uv run --frozen python scripts/dump_contract_fixtures.py --check`.

After a stream has begun, failures produce `error`:

```text
{
  code: "deadline" | "rate_limited" | "upstream_unavailable" | "upstream_error"
        | "retrieval_unavailable" | "audit_unavailable" | "internal",
  detail: "Stream failed; do not treat partial events as a final answer",
  request_id: string,
  retry_after?: integer      // seconds; omitted when there is no advice
}
```

There is no `done` on this path. Clients must handle abrupt transport termination
without `done` as incomplete as well. Use `AbortController`/connection closure to
cancel: the producer, pending queue read, in-flight graph/provider/retrieval work,
and concurrency permit are cleaned up. The stream buffer is bounded to **16
frames**, applies backpressure, and uses task completion rather than a sentinel
that could block cleanup on a full queue. No heartbeat or reconnect/resume
protocol is implemented.

## Grounded calculation and verification

The `calculator` tool is an evidence-bound FinQA-style program, not a free
expression evaluator. Each step is `{op, args}` with `op` in `add`, `subtract`,
`multiply`, `divide`, `exp`, `greater` (1 or 0), `percent_change(old, new)`, or
`table_sum|table_average|table_max|table_min`. Common notation slips (op aliases,
`[c1]`, `steps` as a JSON string) are normalized. Every argument is exactly one of:

- `{citation_id, quote}`: a span of that citation's text containing one
  complete number (layout and case differences are tolerated; an ambiguous quote
  is rejected). The service parses it (commas, `(1,234)` negatives, currency,
  `%`/`percent`/`bps`/`percentage points`, `thousand|million|billion|trillion` and
  `mn|bn|tn`) and records the source value, scale and unit. The single letters
  `k|m|mm|b|t` are a scale only next to a currency (`$5m`, `$5 mm`). Without one,
  a glued letter (`10b-5`, `3m`) is an identifier, and a spaced letter (`5 m`) is a
  unit, so the value stays unscaled
  ([extract_numbers](../services/engine/src/ledger_rag/generation/program.py#L208-L289)).
- `{ref: "#n"}`: the result of an earlier step (0-based).
- `{question_quote}`: a figure stated in the user's question, such as an
  assumption. It is usable but never evidence
  ([_bind_question](../services/engine/src/ledger_rag/generation/program.py#L634-L651)).
- `{constant}`: one of 1, 2, 4, 12, 100, 1000, 1000000, only as the single
  scaling or offset argument of a step that also has an evidence-backed argument:
  either factor of `multiply`, the divisor of `divide`, the exponent of `exp`, or
  `1` in `add`/`subtract` next to a ratio (`1 + growth`). Steps made only of
  constants, constants in table ops, `greater` or `percent_change`, and
  arithmetic on a `greater` result are rejected. 1000 and 1000000 cannot convert
  an amount that already carries a scale or whose scale is unknown.

A table number inherits the scale its caption, column or row declares ("in
millions"); percent, ratio, per-share, per-unit ("per square foot") and count rows are not scaled by the money
caption. A table amount with no declaration has an **unknown** scale, and an
operation cannot mix it with an amount whose scale is stated
([annotate](../services/engine/src/ledger_rag/generation/scale.py#L565-L569)).
The model's evidence carries a `table_scale` note, and each tool result carries
`state_as`, the wording to use in the answer
([state_as](../services/engine/src/ledger_rag/generation/program.py#L1199-L1214)).

The calculator also probes each step for evidence dependence. It recomputes the
step at 4 random substitutions of the distinct evidence values. A step whose
probes all agree, such as `x / x`, `x - x` or `percent_change(a, a)`, does not
depend on the evidence. It is recorded with `evidence_backed: false`, counts as a
constant for later steps, and supports no answer number. A probe that leaves the
real numbers also marks the step as not evidence-backed
([_probe_step](../services/engine/src/ledger_rag/generation/program.py#L958-L989),
[execute_program](../services/engine/src/ledger_rag/generation/program.py#L1055-L1145)).

Each step records its own citation lineage and a result kind: evidence
percentages become ratios (fractions), `percent_change` and `ratio x 100` are
percent, `amount / amount` is a ratio, and adding or tabulating percentages
together with amounts is rejected.

A number the model typed itself, an unknown citation, a partial or ambiguous
span, or a forward reference returns `{"error": ...}` to the model so it can
retry; error text never echoes arguments. Programs are limited to 8 steps,
16 arguments per step (48 total), exponents with magnitude at most 10, results
with magnitude at most 1e30, and Decimal arithmetic (28 digits, half-even).
Division by zero and an undefined percent change are errors.

Numeric verification is deterministic and runs for both profiles (voice adds no
LLM call). Answers are split into sentences or lines; a sentence without its own
`[Cn]` markers inherits its block's markers. Every number in a sentence must
match either a number in that sentence's cited evidence or a step result of a
program bound to one of those citations. Answer years without currency or scale,
citation markers, list markers, dates, ordinals, `Item 7`/`Note 12`/`10-K` style
identifiers and `FY2009`/`Q3` tokens are ignored. Full dates (`March 3, 2010`,
`31 December 2023`) are masked with their year in the evidence too, so a date's
year never supports an amount. A bare year-like value in an evidence table cell
stays a value ([check_numbers](../services/engine/src/ledger_rag/generation/verification.py#L316-L416)).
Matching:

- compares scaled values (`$1.2 billion` matches `1,200 million`), with table
  numbers scaled as their caption, column or row declares, in the evidence and in
  the answer: `$391,035` is not `$391,035 million`, and adding a scale the evidence
  does not state is unsupported. Only a bare number without a currency may drop a
  scale word written in prose (`120` matches `USD 120 million`);
- accepts a number from the question only as an assumption in its own clause ("if
  revenue grew 10%"), as a denied premise ("not $500 million") or in a comparison
  that holds for the figure just before it ("$391 million is above $350 million",
  "below the $600 million threshold"). "As you stated, revenue was $500 million" is
  unsupported. A result calculated from such a number needs the same wording ("it
  would be $430 million");
- allows rounding to the answer's displayed precision (`15.3%` matches
  `15.27 percent`), capped at `LEDGER_VERIFICATION_MAX_ROUNDING_RATIO` (5%);
  `LEDGER_VERIFICATION_RELATIVE_TOLERANCE` (default 0) adds a relative tolerance;
- requires compatible units: a percentage is never supported by a currency or
  scaled amount. Program results only support sentences citing that step's own
  lineage, and only by kind: a ratio supports a percentage via x100 (`0.2534`
  supports `25.3%`, never `0.25%`) or a bare multiple (`1.25x`), never a currency
  or scaled amount; a percent result supports only percentages; amounts are
  compared at full scale; `greater` results and pure 1,000 / 1,000,000 conversion
  steps support nothing;
- checks numbers glued to letters (`3.5x`, `12k`, `40m`) using their mantissa and
  any known scale, so they cannot slip through unverified. Spaced and glued scale
  letters (`$5 B`, `$5 mm`, `$1.2T`, `$1.2 tn`) are read as scales;
- counts digit groups that it cannot parse, such as non-US grouping (`87,5%`,
  `€1.234,5`, `₹12,34,567`), as unsupported. A group copied verbatim from a cited
  quote is supported as written
  ([unparsed_numbers](../services/engine/src/ledger_rag/generation/program.py#L297-L310));
- compares magnitudes and then the side of zero. "Net income of $1,234 million" is
  unsupported when the evidence shows `(1,234)` or a loss; "a net loss of $1,234 million",
  "decreased by 5%", "a decline of $20 million", "negative $1.2 million" and "an outflow of"
  are supported. Where the wording settles no sign, the match stands: parentheses around costs
  and other outlays are layout, and the change of a loss may go either way
  ([polarity](../services/engine/src/ledger_rag/generation/polarity.py)).

`LEDGER_VERIFICATION_MODE` is `enforce` (default: abstain with status `failed`),
`flag` (keep the answer with status `unverified`) or `off` (status `skipped`).

`LEDGER_GROUNDEDNESS_VERIFIER=lettucedetect` (default `off`) also posts the
answer and cited quotes to [the Modal verifier](../compute/verifier.py)
(`LEDGER_GROUNDEDNESS_VERIFIER_URL`, `..._API_KEY`; HTTPS outside development),
for chat only and only after the deterministic checks pass. A score below
`LEDGER_GROUNDEDNESS_VERIFIER_MIN_SCORE` (0.5) fails or flags the answer. A
timeout (`..._TIMEOUT_SECONDS`, 1.5 s) or error fails open to the deterministic
result with reason `verifier_unavailable`. Its 2026-10-31 smoke test measured
latency only (33 ms warm server-side median on a small Modal GPU, about 0.56 s
warm round trip through the Modal client, 42 s on a cold start). No accuracy has
been measured on Ledger data.

`AbstentionPolicy` then decides from explicit features: no validated answer,
failed verification, top retrieval score below `LEDGER_ABSTAIN_MIN_TOP_SCORE`
(default unset, because memory, RRF and reranker scores use different scales),
citation coverage below `LEDGER_ABSTAIN_MIN_CITATION_COVERAGE` (default 0), and
tool errors above `LEDGER_ABSTAIN_MAX_TOOL_ERRORS` (default unset;
[source](../services/engine/src/ledger_rag/generation/abstention.py#L80-L81)). **These
thresholds are not calibrated.** `calibrated` is always `false` until they are
fitted on FinQA dev data (never the test split); the exposed `features` exist
for that fit.

```mermaid
sequenceDiagram
    participant LLM
    participant Tools as tools node
    participant Program as program.execute_program
    participant Validate as validation node
    participant Verifier as Modal verifier (optional)
    participant Policy as AbstentionPolicy
    LLM->>Tools: calculator {steps:[{op, args:[{citation_id, quote}, {ref}, {question_quote}, {constant}]}]}
    Tools->>Program: bind quotes to cited evidence
    alt unbound literal, bad span or limit exceeded
        Program-->>Tools: ProgramError
        Tools-->>LLM: {"error": "..."} (retry)
    else valid
        Program-->>Tools: Calculation (steps, provenance, result)
        Tools-->>LLM: {result, citation_ids, steps}
    end
    LLM->>Validate: final answer with [Cn] markers
    Validate->>Validate: citation IDs exist, per-sentence numeric provenance
    opt chat, enabled and deterministic checks passed
        Validate->>Verifier: POST /v1/verify (bearer, timeout)
        Verifier-->>Validate: supported_score or fail open
    end
    Validate->>Policy: features (scores, verification, coverage, tool errors)
    Policy-->>Validate: AbstentionDecision
    Validate-->>LLM: Answer + calculation + verification + abstention
```

### Calculated answers

A question that asks for a figure, a calculation or a yes/no comparison of figures takes the
numeric route first, in chat (default and corrective) and in voice
([numeric.py](../services/engine/src/ledger_rag/orchestration/numeric.py)). A deterministic
classifier decides; other questions, including "What was revenue in 2024?", keep their path.

1. The authorized chunks become one page: grouped by document and page in rank order, without
   duplicates, each under its title, company, fiscal year, page and section where known. The
   wider `parent_text` indexed with a chunk is used while the budget lasts (16,000 characters
   in chat, 6,000 in voice). The citation then quotes that wider text, so it can be longer
   than in the earlier `evidence` event.
2. The model writes one expression over numbers it copied from the page. Chat samples
   `LEDGER_SOLVER_SAMPLES` (default 3; the first at temperature 0, the others at 0.7) and the
   executed values vote; ties go to the first sample. Voice takes one sample.
3. Every number must be found in the evidence, or in the question as an assumption or a
   threshold. It becomes an exact citation span for the calculator above, which applies table
   scales once. A number that could be two different figures, rows of two tables under one
   label, growth over the later period and division by zero make a program invalid.
4. The sentence is written by code, not by the model: value, unit and scale from the
   calculator, names and periods from the evidence, then the markers. A small model therefore
   cannot drop a scale or a sign while it writes, and no further call is needed. The answer
   passes the same citation and numeric validation, abstention, PII and audit steps as others.

If no program is valid, chat goes on with the tool loop and voice with its single completion.
That is visible as the span attribute `rag.solver.outcome` and in
`ledger_solver_outcomes_total{profile,outcome}`: `answered`, `declined` (the model says the
page lacks the figures), `invalid`, `rejected` (the sentence failed validation),
`no_evidence`, `no_time`, `timeout`, `provider_rejected` (HTTP 400, for example a model that
accepts no temperature) and `provider_error`. A provider that fails every sample is an error,
not a reason to fall back. The route uses at most half of the time that is left and does not
start with less than `LEDGER_CHAT_MIN_STEP_SECONDS` for itself.

| LLM calls per question | Chat | Voice |
|---|---|---|
| Numeric, answered by the route | 3 in parallel (the tool loop needs at least 2 in sequence) | 1, as before |
| Numeric, no valid program | 3 more than before | 1 more than before |
| Any other question | unchanged | unchanged |

The counts are asserted by tests with a scripted provider. **Answer quality of this route is
not measured.** The published FinQA and TAT-QA results used the same instructions and
expression language, but with other samples, exemplars and executor, and without the rules for
retrieved passages that serving adds to the prompt.

## Graph, budgets, and compatibility

Chat uses a typed LangGraph `StateGraph`, shared with corrective RAG
([add_answer_nodes](../services/engine/src/ledger_rag/orchestration/chat.py#L541-L552)):

```text
START -> plan -> solve -> model <-> tools
           |       |        |
           |       |   self_verify -> model        (repair)
           |       |        |
           +-------+-> validation -> END
```

`solve` is the numeric route above. `LEDGER_SOLVER_ENABLED=false` turns it off.

After the `plan` node, a conditional edge can skip the model for a confident
out-of-scope refusal or an evidence-free, search-disabled direct call
([after_plan](../services/engine/src/ledger_rag/orchestration/chat.py#L212-L215)).

- `LEDGER_MAX_TOOL_ROUNDS` (`max_tool_rounds`, default 3, range 1-5) counts
  **model turns that use tools**, not calls. Each turn runs at most 4 calls; extra
  calls get an error result. A turn whose only results are unusable calculator
  arguments is free, at most 2 times. When the rounds are used up, the model is
  asked once more without tools ([tools](../services/engine/src/ledger_rag/orchestration/chat.py#L283-L350)).
  `tool_calls` can therefore exceed the setting.
- `self_verify` checks markers, numeric provenance and truncation. A failed draft
  goes back once with a structured diagnostic if there is evidence and time:
  `LEDGER_CHAT_MAX_REPAIRS` (default 1, range 0-1) and
  `LEDGER_CHAT_MIN_STEP_SECONDS` (default 1.0; the previous completion's duration
  is also required) ([self_verify](../services/engine/src/ledger_rag/orchestration/chat.py#L439-L483)).
  A truncated or tool-budget-exhausted completion is never released.

Tools are sequential, allowlisted, bounded and read-only, under an independent
graph recursion bound. Corrective evidence is deduplicated and capped at 12
citations.

The compiled graph has no checkpointer, store, cache, or request-specific global
state. Each invocation owns its messages, citations, counters, query/principal
snapshot, and async activity callback. Voice runs the numeric route and its single
completion without entering the chat graph. Existing positional
`RagService.generate(..., principal=None)` callers remain compatible; `on_activity`
is an optional keyword-only async callback on `generate` and `retrieve`.
Callback exceptions propagate; callbacks participate in cancellation/deadlines.
Direct service callers still supply their own deadline, as before; HTTP and
voice entry points enforce their existing deadlines.

## Measurement and tracing

- `request_id` matches `X-Request-ID` and links responses with request logs;
  `model`, `retrieval_ms`, `generation_ms`, and `tool_calls` remain available.
  Answer timings are rounded to three decimals. `retrieval_ms` measures initial
  retrieval; corrective searches are part of `generation_ms`. Generation
  includes graph/tool/validation overhead. Callback/backpressure time can be
  included in phase timings; these are not model-only latency measurements.
- Native OTEL spans include `rag.retrieve`, `rag.plan` (inside retrieval),
  `rag.generate`, `rag.chat.plan`, `rag.chat.model`, `rag.chat.tools`,
  `rag.chat.self_verify`, `rag.chat.validation`, per-tool `rag.tool`, and with
  corrective RAG `rag.crag.grade` and `rag.crag.refine`. Plan spans carry only enum,
  count, boolean and timing `rag.plan.*` attributes (route, decision source and
  confidence, operation, rewrite method, sub-query/company/year/metric counts),
  never the question, history, rewritten query or entity values.
  They retain nesting and timing, with fixed stage/tool identifiers, model name,
  counts, profile, and abstention metadata. New spans and the HTTP root record
  error status without capturing exception text, stack traces, or input/output.
- Existing Prometheus retrieval/generation latency and abstention metrics remain.
  There is no fabricated token usage, monetary cost, semantic score, or claim of
  full GenAI semantic-convention instrumentation.
- OTLP remains disabled unless `LEDGER_OTLP_ENDPOINT` is configured. LangGraph
  transitively installs LangSmith, but automatic LangSmith tracing is explicitly
  disabled for these invocations, even if tracing environment flags are set.
  No Langfuse SDK, tracer callback, graph-state export, or paid call was added.

### Optional existing Langfuse OTLP route

The existing exporter can be configured with
`LEDGER_OTLP_ENDPOINT=https://<your-langfuse-host>/api/public/otel`; it appends
`/v1/traces`. Use a protected `LEDGER_OTLP_HEADERS` JSON value (declared in the secret manifest) containing
`Authorization: Basic <base64(public-key:secret-key)>` and, for v4 ingestion,
`x-langfuse-ingestion-version: "4"`. Choose the correct regional or self-hosted
endpoint. Do not put credentials in URLs, source control, logs, or browser code.
This is an **optional configuration route**, not a verified live Langfuse
deployment or a full Langfuse generation/evaluation integration.

The checked-in `deploy/observability/otel-collector.yaml` retains `http.request.method`,
`http.response.status_code`, `http.route`, and `error.type`, plus these safe
fixed-enum, count, and boolean span attributes:
`rag.stage`, `rag.tool`, `rag.profile`, `rag.tool_calls`, `rag.abstained`,
`rag.citation_count`, `retrieval.hit_count`, and the `rag.plan.*` keys listed
above. Collector-routed traces therefore
retain this metadata alongside span structure, timing, and status.
`gen_ai.request.model` remains excluded because configured model strings are not
sanitized. Queries, prompts, history, tool arguments, and raw tool results are not
allowlisted. This does not establish full GenAI instrumentation or verify a live
Langfuse deployment.

## Verification and limits

Focused offline tests cover actual compiled-graph invocation, node spans,
real callback timing, nested corrective retrieval, principal/history isolation,
budgets, malformed/rejected tools, citation abstention, history validation,
failure sanitization, bounded buffering, disconnect/deadline cleanup, and tracing
disablement. Run:

```bash
uv run ruff check .
uv run mypy
uv run pytest services/engine/tests/unit/test_chat_graph.py services/engine/tests/integration/test_chat_stream.py
```

These use deterministic providers/local retrieval, not paid models or external
tracing. Citation-marker validation is **not semantic entailment or financial
correctness verification**. History isolation tests do not prove an LLM immune
to prompt injection. The graph does not add durable memory, checkpoint replay,
human approval, token streaming, full GenAI telemetry, automatic evaluations,
or measured model-quality improvements. Existing evaluation tooling remains
separate; no benchmark score or production performance result is claimed here.

Official references consulted through Context7:
[LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api),
[Graph API usage](https://docs.langchain.com/oss/python/langgraph/use-graph-api),
[LangGraph observability](https://docs.langchain.com/oss/python/langgraph/observability),
[Langfuse native OpenTelemetry](https://langfuse.com/integrations/native/opentelemetry).
