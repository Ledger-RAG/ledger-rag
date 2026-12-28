# ADR 0006: Voice becomes a separate channel service

- Status: accepted; implementation in progress in [`services/voice`](../../services/voice/).
  The in-process gateway is removed only after the gates below pass
- Date: 2026-11-09

## Context

Today voice is ~1,500 lines in `src/ledger_rag/voice/`, mounted as a router in the
engine's FastAPI process. It calls `RagService` in-process and shares the engine's
settings, rate limiter, metrics and process lifetime. It uses energy VAD, then
uploads each finished utterance to an OpenAI-compatible batch STT endpoint, and
streams OpenAI-compatible TTS. Twilio sessions authenticate with a
custom-parameter token whose signed minting flow was never built. Only synthetic
lifecycle tests exist.

The product goal is one evidence-first engine serving several channels (IVR,
chat workspace, MCP, future integrations) with the lowest end-to-end latency the
invariants allow, vendor bake-offs for speech, and a single maintainer.

## Decision

1. **Process and deployment boundary.** Voice runs as its own service,
   `ledger-voice`: its own container or Modal app, dependencies, scaling, deploys
   and secrets route. It stays in this repository (a separate workspace package
   with the same lockfile, CI and `ledgerctl`), so contract changes are atomic.
2. **Contract.** Voice is an ordinary client of the engine's public HTTP API:
   `POST /v1/query` with `profile=voice`. The engine keeps enforcing the voice
   bounds server-side (at most three chunks, no tools or reranker, deadlines,
   validated output only), whichever client calls. Voice keeps its own small
   typed client models, checked against generated engine fixtures in CI the
   same way the web workspace is. It imports no engine internals.
3. **Identity.** Voice authenticates to the engine as a per-line service
   principal: each phone line maps to one tenant's client credential with the
   `reader` role. Caller-supplied tenant or group data is never forwarded. Twilio
   connections are verified (`X-Twilio-Signature` plus a per-call token) before
   any media is processed.
4. **Media pipeline.** Build on [Pipecat](https://pypi.org/project/pipecat-ai/)
   (BSD-2-Clause, pinned to an exact version) for the WebSocket transport, Twilio
   serializer, STT/TTS services, turn detection and interruptions. Ledger owns:
   - the answer step: a frame processor turns a finished caller turn into one
     engine query (retried once when that can help) and speaks only the validated
     answer, rendered for speech with its first source named, or fixed phrases.
     Requests such as repeat, goodbye or a transfer are
     [handled without the engine](../../services/voice/src/ledger_voice/answer.py#L250-L274).
     The pipeline contains **no LLM service**, so no model token can reach TTS;
   - session and frame bounds, connection authentication and redacted telemetry.

   Start with ElevenLabs Scribe v2 Realtime and Flash v2.5 TTS at 8 kHz PCM (Pipecat's
   Twilio serializer converts mu-law in and out), with `keyterms` from the company
   gazetteer. Pipecat 1.14's ElevenLabs service supports only `manual` (Pipecat VAD)
   and `vad` commits, so turns end by Silero VAD plus the Smart Turn v3 model owned by
   the answer step; ElevenLabs' `turn_prediction` mode is not exposed there. Other
   vendors become configuration for the bake-off.
5. **Placement.** Run on Modal CPU containers in the same region as the engine,
   Qdrant and the Twilio processing region, warm during test windows. Twilio
   media connects directly to this service, not through Cloudflare Workers.
   Cloudflare's role (web workspace, public HTTP front door) is a separate decision.
6. **Migration.** The in-process gateway stays until the new service passes every
   gate. It is then removed from the engine together with the `voice_*` settings.
   Production never runs both paths.

## Trade-offs

| Concern | In-process (today) | Separate service (chosen) |
|---|---|---|
| Latency | No hop between voice and engine | One extra same-region HTTPS call on a kept-alive connection, expected in single-digit milliseconds against hundreds per STT, LLM and TTS stage. An estimate until gate 5 measures it |
| Failure isolation | An engine deploy drops live calls; a call surge consumes query admission | Independent deploys and draining; separate admission limits |
| Least privilege | The internet-facing media process holds Gemini, Qdrant and FRED keys | Holds only the ElevenLabs key, Twilio auth token and its engine client credential |
| Dependencies | Audio/ML packages would enter the engine image | Pipecat's tree (numpy, numba, onnxruntime, ...) stays in the voice image |
| Scaling | One unit for 15-minute sessions and sub-second queries | Sessions scale by concurrent calls; the engine by query load |
| Reuse | Voice uses private in-process calls | Voice proves the public contract works for a real-time channel |
| Cost of the split | One deployable | Two deployables, service auth, contract versioning, cross-service tracing |

## Alternatives considered

| Option | Verdict |
|---|---|
| Keep voice in-process | Acceptable for a single-container demo; rejected for the multi-channel product for the reasons above |
| Separate repository | Rejected: version skew and duplicated CI/secrets tooling for one maintainer; a monorepo keeps contract changes atomic |
| Evolve the custom gateway | Viable fallback if a Pipecat gate fails. Not primary: each vendor needs a bespoke streaming client, turn detection and barge-in must be hand-built, and the bake-off costs more |
| [LiveKit Agents](https://www.evalgent.com/blog/pipecat-vs-livekit) | WebRTC-first and reaches the phone network through SIP plus a LiveKit server. More infrastructure than Twilio Media Streams needs; revisit for browser-first voice |
| Managed agents (ElevenLabs Agents, Vapi, Retell) with a custom-LLM hook | Fastest demo, but the vendor owns turn-taking and telemetry, bills per minute and processes the data, and stage latencies are hard to measure. Kept only as a possible measured baseline |
| Speech-to-speech models (Gemini Live, realtime APIs) | Rejected for answers: they speak model output before citation validation. Usable as an STT-only arm |
| Gateway on Cloudflare Workers/Containers | Rejected for the media path now. Twilio streams from its processing region, not from the caller, so edge placement adds nothing, while it adds a cross-cloud hop to the engine and GPUs |

Pipecat risks: weekly releases (1.8.1 on 2026-08-27 to 1.15.0 on 2026-10-29),
including changed interruption semantics in 1.11. It is therefore pinned exactly
and upgraded only after the voice regression suite passes.

## Gates before removing the in-process gateway

1. **Validated speech only.** A test asserts the pipeline has no LLM service and
   that TTS receives only engine-validated answers or fixed and configured phrases
   ([to_speakable](../../services/voice/src/ledger_voice/engine.py#L137-L154)).
2. **Security parity.** Twilio signature and per-call token are checked before
   media; browser-origin WebSockets are rejected; the current frame, session,
   transcript and deadline bounds are ported with their tests. The in-process
   gateway also checks the `reader` role before it spends the `voice` quota. It
   closes with 1008 on failed authentication or a missing role, and with 1013 on an
   exhausted quota, a server error or an audit-log outage
   ([_authenticate](../../services/engine/src/ledger_rag/voice/transport.py#L103-L144),
   [audit-outage test](../../services/engine/tests/integration/test_enterprise_wiring.py#L598-L616)).
   The engine applies the same role-before-quota order to `POST /v1/query`, where the
   voice quota and reserved slots also need the `voice` role.
   Automated tests in [`services/voice/tests`](../../services/voice/tests/) now
   cover capacity exhaustion (`1013`), `max_message_bytes` (pre-start `1008` and
   mid-session `1009`), `max_call_seconds` (normal `1000` close) and engine
   failures. `401`/`403` logs an error, speaks nothing from the pipeline and closes
   `1008`. `429`/`503` speaks the busy prompt; other `5xx` statuses, timeouts and
   connection errors speak the failure prompt. These keep the call, which closes
   `1013` only after `LEDGER_VOICE_MAX_ENGINE_FAILURES` (default 3) such replies in
   a row. `400`/`422` speaks a fixed rephrase request and keeps the call
   ([EngineClient.answer](../../services/voice/src/ledger_voice/engine.py#L175-L199),
   [failure count](../../services/voice/src/ledger_voice/answer.py#L331-L356),
   [_SessionWebSocket](../../services/voice/src/ledger_voice/app.py#L64-L113),
   [close handling](../../services/voice/src/ledger_voice/app.py#L197-L206)).
   When the service ends the stream on a failure or for a transfer, it does not hang
   up. Twilio runs the TwiML after `<Connect>`: a fixed apology, or a transfer when
   `LEDGER_VOICE_TRANSFER_NUMBER` is set
   ([_after_stream](../../services/voice/src/ledger_voice/app.py#L448-L460),
   [transfer](../../services/voice/src/ledger_voice/app.py#L208-L212)).
   A speech service that stops working, or speech that never becomes audible, takes
   the same route ([speech_failed](../../services/voice/src/ledger_voice/app.py#L217-L224)).
3. **Barge-in.** Caller words during playback send Twilio `clear` and cancel TTS
   work. Noise and fillers neither stop playback nor cancel the engine call
   ([_heard](../../services/voice/src/ledger_voice/answer.py#L190-L207)). A new question cancels the engine call in
   flight. Automated tests in
   [`test_voice_app.py`](../../services/voice/tests/test_voice_app.py) assert
   `clear`, cancellation of in-flight engine and TTS work, zero leaked
   tasks, and restored `max_calls` capacity with fake speech services.
   [`test_voice_turns.py`](../../services/voice/tests/test_voice_turns.py) covers noise or a filler while
   the engine works, a reply held while the caller makes a sound, noise and real
   words during playback, a question split by a pause, a late first segment and a
   transcript without VAD.
   [`test_voice_failures.py`](../../services/voice/tests/test_voice_failures.py) covers a dead STT or TTS
   service. Live barge-in on a real call with Twilio and ElevenLabs remains open.
4. **Long sessions on Modal.** A 15-minute WebSocket session survives with the
   function timeout above the session limit. Modal's documentation pages checked
   on 2026-11-09 state no WebSocket duration or idle limit, so this is measured.
   The service itself asks a silent caller once, at half of
   `LEDGER_VOICE_IDLE_TIMEOUT_SECONDS` (default 120 s), and says goodbye at the
   next such silence; the pipeline worker's idle timeout is the backstop
   ([idle_timeout_seconds](../../services/voice/src/ledger_voice/config.py#L69-L71),
   [_caller_silent](../../services/voice/src/ledger_voice/answer.py#L295-L303),
   [pipeline worker](../../services/voice/src/ledger_voice/app.py#L260-L268)). The
   gate-4 deployment raises it above the call limit through
   `LEDGER_DEPLOY_VOICE_IDLE_TIMEOUT_SECONDS`
   ([DEPLOY_OVERRIDES](../../services/voice/modal_app.py#L31-L49)).
5. **Latency.** End-of-speech to first audio byte sent to Twilio is measured per
   stage (turn commit, engine, TTS first byte, transport) on recorded 8 kHz
   financial questions, reported as p50/p95 with sample counts. The engine hop
   is included. The service logs one `voice_turn_latency` record per turn with a spoken reply,
   including the fixed busy, failure and rephrase prompts. Each record holds the turn `outcome`
   and numbers only, with no transcript or answer text: VAD stop wait, turn commit,
   engine, TTS first byte, transport, and `server_ms` from estimated end of speech to
   the first reply `media` write
   ([TurnLatency](../../services/voice/src/ledger_voice/latency.py#L95-L202),
   [TTSAudioProbe](../../services/voice/src/ledger_voice/pipeline.py#L51-L68),
   [first media write](../../services/voice/src/ledger_voice/app.py#L76-L89)).
   An interrupted turn, or a turn without audio, logs nothing. The audio stages count
   only the reply itself: a spoken "One moment." is reported as `filler` with its own
   `first_sound_ms`.
   `server_ms` excludes network time to and from the caller. The simulator's
   `end_of_audio_to_first_reply_ms` includes it. At call end, the service logs one
   `voice_call_latency` summary with p50, p95 and sample counts per stage over
   answered, abstained, truncated and too-long turns
   ([call summary](../../services/voice/src/ledger_voice/app.py#L297-L307)).
   `ledger-voice-latency` reports p50, p95 and sample counts per stage from saved logs
   and simulator output. By default it counts only those four outcomes, which leaves
   out busy, failed and blocked turns. The `--all-outcomes` flag includes them
   ([main](../../services/voice/src/ledger_voice/latency.py#L273-L296)).
6. **Contract.** CI checks the engine `Answer` fixtures against the voice
   client models.

### Gate status (2026-12-28)

The call-handling changes and tests of 2026-12-28 had not run in CI when this table
was updated.

| Gate | Status | Evidence |
|---|---|---|
| 1. Validated speech only | Passes in CI | `test_voice_pipeline.py` structural guard and speech-path tests |
| 2. Security parity | Passes in CI | `test_voice_app.py` and `test_voice_engine.py` (signature, token, origin, bounds, engine failure handling); `test_voice_failures.py` |
| 3. Barge-in | Passes in CI with fake speech services; **live call not run** | `test_voice_app.py` barge-in tests and `test_voice_turns.py`; the live check is in the runbook |
| 4. Long sessions on Modal | **Not run** (paid) | [Voice live gates runbook](../VOICE_LIVE_GATES.md) |
| 5. Latency | **Not run** (paid); per-stage instrumentation exists and passes local tests with fake speech services | [Voice live gates runbook](../VOICE_LIVE_GATES.md); `test_voice_latency.py` and the per-stage log test in `test_voice_app.py` |
| 6. Contract | Passes in CI | `test_generated_engine_fixtures_satisfy_the_voice_contract` |

CI runs these tests through the root `pytest` test paths, which include
`services/voice/tests` ([pyproject.toml](../../pyproject.toml#L118-L124)).
The in-process gateway therefore stays.

## Consequences and follow-ups

- `services/voice` (package `ledger_voice`) with a Modal app and the `modal-voice`
  secret target carrying only the speech key, Twilio credentials, the stream-token
  key and its engine credential. In dev, that credential is the demo token
  ([manifest](../../config/secrets.toml#L75-L80)); no per-line principal exists yet. Implemented 2026-11-09: signed webhook with per-call
  single-use tokens, Pipecat pipeline without an LLM and a structural guard, answer
  step that owns turn detection (avoiding Pipecat's system-before-data frame race),
  INFO logging floor (Pipecat logs transcripts at DEBUG) and a Twilio simulator for
  gate 5. Not yet exercised with live ElevenLabs, Twilio or Modal; the
  [live gates runbook](../VOICE_LIVE_GATES.md) lists the paid runs and their cost.
- [Architecture](../ARCHITECTURE.md#4-voice-lifecycle) marks the in-process
  gateway as transitional.
- Latency follow-up that keeps the invariant: the engine validates numbers per
  sentence already, so it could stream *validated sentences* (an additive SSE
  event). Voice would then start TTS on the first validated sentence instead of
  waiting for the whole answer.

Sources: [Pipecat on PyPI](https://pypi.org/project/pipecat-ai/),
[Pipecat supported services](https://docs.pipecat.ai/server/services/supported-services),
[Pipecat ElevenLabs STT](https://docs.pipecat.ai/api-reference/server/services/stt/elevenlabs),
[Pipecat custom frame processors](https://docs.pipecat.ai/pipecat/fundamentals/custom-frame-processor),
[ElevenLabs realtime STT](https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime),
[Twilio Media Streams security](https://www.twilio.com/docs/global-infrastructure/firewall-configurations/media-streams-configuration),
[Twilio edge locations](https://www.twilio.com/docs/global-infrastructure/understanding-edge-locations),
[Modal web endpoints](https://modal.com/docs/guide/webhooks),
[Modal timeouts](https://modal.com/docs/guide/timeouts).
