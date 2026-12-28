# ledger-voice

Voice channel for Ledger ([ADR 0006](../../docs/adr/0006-voice-channel-service.md)).
It takes calls over Twilio Media Streams, builds a Pipecat pipeline with **no LLM**,
asks the engine's public API (`POST /v1/query`, `profile=voice`) and speaks only the
validated answer or a fixed phrase.

```
Twilio --> /twilio/voice (signature check, per-call token)
       --> /twilio/media --> VAD --> Scribe v2 Realtime --> EngineAnswer --> Flash v2.5 --> caller
                                                               |
                                                engine /v1/query (profile=voice)
```

| Module | Role |
|---|---|
| `app.py` | FastAPI service: Twilio webhook, media WebSocket, health, session limits |
| `answer.py` | Turn detection plus the only producer of speech; holds or merges a question instead of losing it |
| `dialog.py` | Fixed phrases and small talk: greeting, hello, goodbye, requests for a person |
| `spoken.py` | Deterministic wording of amounts, percentages, periods, ranges, table units and negatives for speech |
| `engine.py` | Engine contract client, connection warm-up and retry limits |
| `pipeline.py` | Pipeline builder and the guard that rejects any LLM or misordered speech path |
| `tokens.py` | Short-lived, single-use, call-bound stream tokens |
| `logs.py` | Logging floor at INFO (Pipecat logs transcripts at DEBUG) |
| `simulate.py` | Twilio simulator: plays a WAV as a call, measures end of speech to first reply audio |
| `latency.py` | Per-stage latency of the reply's own audio (`voice_turn_latency` logs; a filler's first sound is a separate field) and the `ledger-voice-latency` p50/p95 summarizer. The simulator's first-audio figure can be the filler |
| `modal_app.py` | Modal deployment (not deployed yet) |

## Run locally

Settings come from `config/env/dev.env` and the SOPS store via `ledgerctl`
(`LEDGER_VOICE_*`). Start the engine, then this service, then simulate a call:

```bash
ledgerctl run -- uv run uvicorn ledger_rag.api.app:app --port 8080 --no-access-log
ledgerctl run -- uv run --package ledger-voice ledger-voice          # 127.0.0.1:8090
say -o question.wav --data-format=LEI16@8000 "What was Aurora revenue in 2024?"
ledgerctl run -- uv run --package ledger-voice ledger-voice-sim question.wav
```

The engine token (`LEDGER_VOICE_ENGINE_TOKEN`) must belong to a principal with the roles
`reader` and `voice`; without `voice`, calls share the ordinary chat quota and slots.

Live calls need `LEDGER_ELEVENLABS_API_KEY` (and a voice id). Real phone calls also
need `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, a public HTTPS URL
(`LEDGER_VOICE_PUBLIC_URL`, e.g. a `cloudflared` tunnel) and the dialled number in
`LEDGER_VOICE_ALLOWED_NUMBERS`. Point the Twilio number's voice webhook at
`<public URL>/twilio/voice` (HTTP POST).

| Optional setting | Effect |
|---|---|
| `LEDGER_VOICE_GREETING` | First words of a call; empty for none |
| `LEDGER_VOICE_TRANSFER_NUMBER` | E.164 number for callers who ask for a person; needs the Twilio SID and token |
| `LEDGER_VOICE_ENGINE_FILLER_SECONDS` | Says "One moment." when the engine takes longer; `0` disables |
| `LEDGER_VOICE_TURN_STOP_SECONDS` | Silence that ends a turn the turn model thinks is unfinished |
| `LEDGER_VOICE_MAX_ENGINE_FAILURES` | Failed or busy replies in a row before the call ends |

## Tests

```bash
uv run pytest services/voice/tests
```

Automated tests cover ADR 0006 gates 1, 2 (signature/token/origin checks,
capacity exhaustion, `max_message_bytes`, `max_call_seconds`, and engine
`401`/`403`/`429`/`5xx`/transport failure close codes), 3 (barge-in `clear`,
in-flight engine/TTS cancellation, task cleanup, and session capacity), and 6
(engine `Answer` contract fixtures) using mocked engine/speech services. The
ADR's live gates (15-minute Modal sessions, measured latency, real barge-in on a
call) are still open; the [live gates runbook](../../docs/VOICE_LIVE_GATES.md) lists
the paid runs, their prerequisites and expected cost.
