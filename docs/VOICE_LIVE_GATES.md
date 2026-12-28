# Voice live gates runbook (ADR 0006 gates 4 and 5)

Gates 1, 2, 3 and 6 of [ADR 0006](adr/0006-voice-channel-service.md) are checked by
tests in CI. Gates 4 (a 15-minute WebSocket on Modal) and 5 (measured latency) need
paid, live runs, and real barge-in on a phone call is checked in the same session.
This page lists every command so an operator can approve the spend once and run
them in one sitting. **Nothing here has been run yet.** The in-process gateway stays
until every gate has passed.

## What it costs

Measured nothing yet; these are list prices checked on 2026-12-03, rounded up.

| Item | Use | Expected cost |
|---|---|---|
| Modal CPU container (2 cores, 2 GiB, region unpinned) | ~1 hour in total, including the 5-minute scale-down after each run | about $0.11 per hour ($0.0000131/core/s, $0.00000222/GiB/s) |
| ElevenLabs Scribe v2 Realtime | ~1 hour of open STT sessions (the 15-minute session streams silence) | $0.22 per hour, plus $0.08 per hour if keyterms are configured |
| ElevenLabs Flash v2.5 TTS | ~25 answers of at most 400 characters | within the free tier's 10,000 characters per month |
| Engine LLM (dev profile: Gemini Flash) | ~25 questions over four fictional documents | a few cents |
| Twilio (trial account) | one trial number, a few minutes of inbound calls and Media Streams | charged to the trial balance |

Expected total: **under $1**. Suggested hard cap for the approval: **$5**. Modal,
ElevenLabs and Twilio dashboards show the real spend afterwards; record it below.

## State of the prerequisites (checked 2026-12-03)

| Prerequisite | State |
|---|---|
| `ledgerctl status`: ElevenLabs key, Twilio SID and auth token, stream secret, Modal tokens, dev demo token | all set in dev and prod; `dev/modal-voice` last pushed 2026-11-09, before the engine token was added to it |
| ElevenLabs plan | free tier, 0 of 10,000 TTS characters used this month |
| Twilio | **trial** account with **no phone number**. A trial number is free; trial calls play a short notice first and can only come from verified caller IDs |
| Modal | `dev` environment active; `ledger-voice` not deployed |
| Engine reachable from Modal | **no**: there is no hosted engine. The runbook exposes the local dev engine (demo auth, fictional seed data) through a temporary Cloudflare quick tunnel |
| `cloudflared` | **not installed** (`brew install cloudflared`) |

The dev voice deployment authenticates to the engine with the dev demo token
(`config/secrets.toml` delivers `LEDGER_DEMO_TOKEN` to `modal-voice` as
`LEDGER_VOICE_ENGINE_TOKEN`, dev only). Production needs a per-line service principal
(ADR 0006 decision 3) and is out of scope here.

## 0. One-time setup (free)

```bash
brew install cloudflared
# Twilio console: buy the free trial number (Phone Numbers > Buy a number, voice-capable),
# and verify the phone you will call from (Verified Caller IDs).
```

## 1. Start the engine and a tunnel (terminal A and B)

```bash
# A: the dev engine (demo auth, in-memory fictional corpus)
ledgerctl run -- uv run uvicorn ledger_rag.api.app:app --port 8080 --no-access-log
# B: a temporary public HTTPS address for it; note the https://<name>.trycloudflare.com URL
cloudflared tunnel --url http://127.0.0.1:8080
```

The quick tunnel exposes a demo-mode engine that still requires the bearer token.
Stop it (Ctrl+C) as soon as the runs finish.

## 2. Deploy the voice service to Modal (paid from here on)

```bash
ledgerctl push dev --target modal-voice      # adds LEDGER_VOICE_ENGINE_TOKEN to the secret
LEDGER_DEPLOY_VOICE_ENGINE_URL=https://<name>.trycloudflare.com \
LEDGER_DEPLOY_VOICE_PUBLIC_URL=https://<workspace>-dev--ledger-voice-serve.modal.run \
LEDGER_DEPLOY_VOICE_ALLOWED_NUMBERS=+1XXXXXXXXXX \
LEDGER_DEPLOY_VOICE_IDLE_TIMEOUT_SECONDS=960 \
  ledgerctl modal -- deploy services/voice/modal_app.py
curl -fsS https://<workspace>-dev--ledger-voice-serve.modal.run/health/ready
```

`modal deploy` prints the endpoint URL. If it differs from the `PUBLIC_URL` you guessed,
deploy again with the printed one: Twilio signs requests against that exact URL.
These four `LEDGER_DEPLOY_VOICE_*` variables are the only deploy-time overrides
`modal_app.py` accepts (`DEPLOY_OVERRIDES`). They use their own prefix because
`ledgerctl` replaces any `LEDGER_VOICE_*` value from the shell with the profile's.
Secrets come only from the `ledger-voice` Modal Secret.

The idle timeout matters for gate 4: by default the service hangs up after 120 s
without caller speech, transcripts or bot speech (`LEDGER_VOICE_IDLE_TIMEOUT_SECONDS`).
The gate-4 simulator streams silence after one question, so the deployment raises the
idle timeout above the 900 s call limit. Redeploy without that variable after the runs.

## 3. Gate 4: a 15-minute session survives on Modal

The service ends every call at `LEDGER_VOICE_MAX_CALL_SECONDS` (900 s) and the Modal
function timeout is 1,020 s, so a passing run is closed by the service at 900 s, not
by Modal or a proxy earlier.

```bash
say -o /tmp/q1.wav --data-format=LEI16@8000 "What was Aurora revenue in 2024?"
time ledgerctl run -- uv run --package ledger-voice ledger-voice-sim /tmp/q1.wav \
  --url wss://<workspace>-dev--ledger-voice-serve.modal.run/twilio/media \
  --wait 960 --output /tmp/gate4-reply.wav
ledgerctl modal -- app logs ledger-voice    # in another terminal, during the run
```

Pass when all hold:

- the simulator reports a reply (`end_of_audio_to_first_reply_ms` is not null) and
  `server_closed_early_with` is `1000` (the call-duration limit's normal close), after
  roughly 900 s of wall time (`time` shows about 15 minutes, not less);
- the logs show `voice_session_closed` with `seconds` of about 900 and no
  `voice_session_failed`.

A close before 900 s (code 1006 or a dropped connection) fails the gate: record the
time and Modal's log lines, then keep the in-process gateway.

## 4. Gate 5: latency

Simulated calls (the whole pipeline on Modal with live ElevenLabs and the engine; the
simulator stands in for Twilio):

```bash
for i in 1 2 3 4 5; do
  for q in "What was Aurora revenue in 2024?" "What was Aurora operating margin in 2025?" \
           "How much cash did Aurora hold at the end of 2025?" "What was Aurora total debt in 2024?"; do
    say -o /tmp/q.wav --data-format=LEI16@8000 "$q"
    ledgerctl run -- uv run --package ledger-voice ledger-voice-sim /tmp/q.wav \
      --url wss://<workspace>-dev--ledger-voice-serve.modal.run/twilio/media --wait 8 \
      --output /tmp/reply.wav | tee -a /tmp/gate5-sim.log
  done
done
```

That is 20 samples. Keep `ledgerctl modal -- app logs ledger-voice > /tmp/gate5-service.log`
running in another terminal during the loop, then summarize both files:

```bash
uv run --package ledger-voice ledger-voice-latency /tmp/gate5-service.log /tmp/gate5-sim.log
```

It prints n, p50 and p95 (nearest rank, in ms) for each stage. The service logs one
`voice_turn_latency` line per turn with a spoken reply, numbers only, with its
`outcome` and the same `turn` number as that turn's `voice_turn` line. The summary
leaves out `busy` and `failed` turns (fixed prompts after an engine rejection or
timeout) unless you pass `--all-outcomes`; count those separately as failures.

| Stage | From -> to |
|---|---|
| `vad_stop_ms` | silence the VAD waits before deciding speech ended (`stop_secs`) |
| `turn_commit_ms` | VAD decision -> turn committed to the answer step |
| `engine_ms` | engine round trip |
| `tts_first_byte_ms` | speech requested -> first TTS audio |
| `transport_ms` | first TTS audio -> first reply `media` message written to the socket |
| `server_ms` | estimated end of speech (VAD decision minus `stop_secs`) -> first reply media written; excludes network to and from the caller |
| `filler`, `first_sound_ms` | whether "One moment." was spoken, and estimated end of speech -> its first media; the reply's stages never count filler audio |
| `end_of_audio_to_first_reply_ms` | simulator: end of caller audio -> first audio received, network included. It cannot tell a filler from a reply, so run gate 5 with `LEDGER_VOICE_ENGINE_FILLER_SECONDS=0` |

Interrupted turns and turns without audio log nothing. Each call also logs one
`voice_call_latency` summary when it ends, over the same answer turns.

Real phone call (Twilio transport and real barge-in): point the trial number's
**A call comes in** webhook at `https://<workspace>-dev--ledger-voice-serve.modal.run/twilio/voice`
(HTTP POST), call it from the verified phone, ask three questions, and talk over one
answer. Pass for barge-in: playback stops at once, the logs show the turn ended and the
call continues. Hang up, then remove the webhook.

Per-stage numbers count only from live runs; the CI tests use fake speech services
and say nothing about real latency.

## 5. Tear down (stops the spend)

```bash
ledgerctl modal -- app stop ledger-voice
# Ctrl+C the tunnel (terminal B) and the engine (terminal A)
```

`min_containers` is 0, so an idle deployment costs nothing, but stopping the app also
closes the public webhook. Before any later real traffic, redeploy without
`LEDGER_DEPLOY_VOICE_IDLE_TIMEOUT_SECONDS` so the 120 s idle hang-up applies again.

## Results

Fill in after the run and update the gate list in ADR 0006.

| Gate | Date | Result | Samples | Notes |
|---|---|---|---|---|
| 4: 15-minute session | | not run | | |
| 5: end of speech to first audio (simulated) | | not run | | p50 / p95 |
| 5: turn commit stage | | not run | | p50 / p95 |
| 5: engine stage | | not run | | p50 / p95 |
| 5: TTS first byte stage | | not run | | p50 / p95 |
| 5: transport stage | | not run | | p50 / p95 |
| 3: barge-in on a real call | | not run | | |
| Spend (Modal, ElevenLabs, Twilio) | | | | |

Sources for prices: [Modal pricing](https://modal.com/pricing),
[ElevenLabs API pricing](https://elevenlabs.io/pricing/api),
[Twilio US voice pricing](https://www.twilio.com/en-us/voice/pricing/us).
