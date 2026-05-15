# Grok Voice Experiment

This project measures the performance and latency of xAI Grok's two
voice-agent architectures — the **realtime** speech-to-speech model and
a **cascaded** STT + LLM + TTS pipeline — running over LiveKit on
commodity hardware.

Voice pipeline mock-up: USB conference mic/speaker ↔ JACK (via PipeWire)
↔ local LiveKit SFU ↔ xAI Grok, with a switch between xAI's realtime
speech-to-speech model and a cascaded STT + LLM + TTS chain. Built and
benchmarked on a Raspberry Pi 5.

## Hardware

You can wire this up with three independent USB devices (mic, speaker,
camera) — anything PipeWire enumerates and any UVC webcam will work.
We've also tested it with all-in-one units, which simplifies cabling and
audio routing.

**Tested all-in-one (recommended): ROCWARE RC08** — single USB cable,
integrated camera + speaker + sensitive omnidirectional mic. Works out of
the box on Pi 5 with PipeWire: enumerates as a UVC webcam (`/dev/video0`)
plus a mono USB audio device that PipeWire auto-claims as both default
source and default sink. The mono device shape is handled transparently
by `participant.py`'s dynamic JACK port discovery — no code changes
needed.

## Architecture

```
   ROCWARE RC08 (USB)            PipeWire / JACK shim
        │                              │
        ├── capture_MONO ──┐    ┌──> playback_MONO
        │                  │    │
        │            ┌─────┴────┴─────┐
        │            │  participant.py │  (JACK client "GrokVoice")
        │            │  mic_l mic_r    │   ↑ 48kHz mono 20ms frames
        │            │  playback_l/r   │   ↓ int16 ↔ float32 + soxr
        │            └─────┬───────────┘
        │                  │ livekit.rtc.AudioSource / AudioStream
        │                  ↓
        │           ws://127.0.0.1:7880  (LiveKit SFU, room=grok-voice)
        │                  ↑
        │            ┌─────┴───────────┐
        │            │   agent.py      │  (LiveKit Agents worker)
        │            │   xai.realtime. │
        │            │   RealtimeModel │  → wss://api.x.ai/v1/realtime
        │            └─────────────────┘
```

Two processes:
- **`agent.py`** — LiveKit Agents worker. Builds one of two pipelines based
  on the `PIPELINE` env var:
  - `realtime` (default) — `xai.realtime.RealtimeModel`,
    `grok-voice-think-fast-1.0`, voice `Ara`. Single speech-to-speech
    model; xAI handles VAD, transcription, reasoning, and TTS server-side.
  - `cascade` — `silero.VAD` + `xai.STT` + `xai.responses.LLM`
    (`grok-4-1-fast-non-reasoning`) + `xai.TTS`. Discrete stages, each
    with its own metric event, useful for benchmarking where time goes.
  Logs per-turn latency metrics for whichever pipeline is active.
  Auto-dispatches to any new room on the local SFU.
- **`participant.py`** — Headless JACK ↔ LiveKit bridge. Joins the same
  room, publishes mic audio (`source=MICROPHONE`) and plays remote audio
  back through the speaker. JACK via `pw-jack` for low-latency audio I/O
  and clean coexistence with any other PipeWire/JACK clients on the box.

## Prerequisites

- Local LiveKit server already running on `ws://127.0.0.1:7880` (see
  [LiveKit self-hosting](https://docs.livekit.io/home/self-hosting/local/)).
- PipeWire + `pw-jack` shim (`/usr/bin/pw-jack`).
- An xAI account with team credits/licenses enabled — the realtime endpoint
  returns 403 if the team is blocked. Check with:
  ```
  curl https://api.x.ai/v1/api-key -H "Authorization: Bearer $XAI_API_KEY"
  ```
  Look for `"team_blocked": false`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
cp .env.example .env   # fill in XAI_API_KEY; LiveKit creds default to the
                       # local dev server in livekit.yaml
```

## Run

Two terminals from the project root. Set `PIPELINE` in `.env` (or
exported in the shell) to pick the path:

```bash
# T1 — agent worker (must be up before T2 joins the room)
PIPELINE=realtime  .venv/bin/python agent.py dev   # default
# or
PIPELINE=cascade   .venv/bin/python agent.py dev

# T2 — headless mic/speaker participant (note pw-jack wrapper).
# Same command for either pipeline.
pw-jack .venv/bin/python participant.py
```

Order matters: T1 has to be registered with the SFU before T2 creates the
room, otherwise the worker won't be dispatched and Grok will hear nothing.

## Sharing the audio device

If another process is already holding the USB audio device — another
LiveKit participant, a JACK-based voice agent, or anything with the mic
opened exclusive — this demo will either fail to capture or fight for
the device and produce crosstalk. PipeWire generally mediates, but two
voice agents on one device almost always means they hear each other and
both reply.

Stop the conflicting process before bringing this up. If you have
multiple LiveKit agents on the same SFU, also give each its own room via
`LK_ROOM` so they don't both grab every new room — unnamed workers
auto-dispatch to anything created on the server.

## Latency — head to head

Summary of the per-pipeline measurements below, on the same Pi 5 / RC08 /
local LiveKit SFU / xAI account. "Perceived" = LiveKit's
`user_end → agent_speak` event delta.

| Metric                | Realtime          | Cascade                | Δ                     |
|---|---|---|---|
| Perceived (warm)      | ~1370 ms          | ~2300 ms               | +930 ms (~70% slower) |
| Cold first-turn       | ~1100 ms          | ~3600 ms               | +2.5 s (LLM cold)     |
| End-of-turn detection | hidden in S2S     | 720 ms (Silero local)  | local VAD overhead    |
| Provider TTFT         | 1050 ms (S2S)     | 610 ms (LLM only)      | xAI base RTT          |
| Audio-out start       | included in TTFT  | +570 ms (TTS TTFB)     | serial 2nd API call   |
| xAI calls per turn    | 1× WebSocket      | 2× HTTPS (LLM + TTS)   | 2× provider RTT       |

**Realtime wins by ~1 s** because xAI overlaps VAD/STT/LLM/TTS server-side
in one S2S model and streams audio out before the full response is
generated. Cascade pays for local VAD, two serial xAI API round-trips,
and a 1 s LLM cold-start that the realtime endpoint hides.

Detailed per-stage breakdowns and the runs these numbers were taken from
are in the two subsections that follow.

## Latency findings — realtime pipeline

Measured `perceived latency` = time between LiveKit's
`user: speaking -> listening` event and `agent: ... -> speaking` event.
`xai ttft` = xAI's reported time-to-first-token from end-of-turn signal.

| Configuration                        | TTFT (ms)   | Perceived (ms) | Notes                              |
|---|---|---|---|
| `think-fast`, default turn_detection | 1042-1074   | ~1334          | Baseline.                          |
| `think-fast`, server_vad 300/200ms   | ~1050       | ~1370          | What we ship. Tightens silence wait. |
| `grok-voice-fast-1.0`, server_vad    | 935-1752    | 1234-2046      | Worse variance, not a win.         |
| `semantic_vad`                       | n/a         | n/a            | **Not supported by xAI.**          |

**Conclusions (realtime):**
- TTFT floor on `grok-voice-think-fast-1.0` is ~1050 ms — xAI's
  server-side voice inference cost. No client-side knob removes it.
- Framework + LiveKit + USB audio overhead adds ~300 ms on top, giving a
  ~1350 ms perceived floor.
- The `grok-voice-fast-1.0` ("no-think") variant is **not faster** in
  practice and is noticeably more variable. Reverted.
- `semantic_vad` is silently dropped by xAI's "OpenAI-compatible" API; it
  returns `"Input should be 'server_vad'"` on session update. Only
  `server_vad` is usable on this provider.
- Tightening `silence_duration_ms` (500 → 300) reduces real end-of-turn
  wait by ~200 ms — but our `perceived` anchor fires *after* xAI's VAD,
  so the gain is subjective rather than visible in the metric.

## Latency findings — cascade pipeline

`PIPELINE=cascade` emits four metric events per turn instead of one. The
per-event log lines show where each stage's wall-clock goes:

| Log line       | Field          | Means                                                 |
|---|---|---|
| `eou`          | `end_of_utterance` | Silero VAD's silence-to-decision delay.           |
| `stt`          | `duration`         | xAI STT request: audio in → final transcript. Near-zero with streaming. |
| `llm`          | `ttft`             | xAI LLM: prompt in → first text token.            |
| `tts`          | `ttfb`             | xAI TTS: first text in → first audio byte out.    |
| `perceived latency` | n/a           | Same metric as realtime: user_end → agent_speak.   |

Stages overlap via streaming (LLM tokens start hitting TTS before LLM
finishes), so `perceived` is roughly `eou + llm.ttft + tts.ttfb` plus
framework overhead — not the sum of all `duration`s.

Measured on three consecutive turns, `grok-4-1-fast-non-reasoning` LLM,
`xai.STT` (streaming), `xai.TTS` voice `Ara`, Silero VAD endpointing
defaults:

| Turn  | eou (ms) | stt (ms)  | llm ttft (ms) | tts ttfb (ms) | perceived (ms) | notes      |
|---|---|---|---|---|---|---|
| 1     | 859      | 0 (stream) | **1717**     | 606            | **3583**       | LLM cold   |
| 2     | 627      | 0          | 612          | 564            | 2217           | warm       |
| 3     | 883      | 0          | 609          | 534            | 2426           | warm       |

**Conclusions (cascade):**

- **Warm perceived ≈ 2.3 s, vs realtime ~1.4 s — cascade is ~65–70% slower
  on this xAI stack.** Realtime wins by a clear margin because it overlaps
  VAD/STT/LLM/TTS server-side in one S2S model.
- **LLM cold-start tax: ~1.1 s on the first turn** (1717 ms vs ~610 ms
  warm). The realtime endpoint doesn't show this — `RealtimeModel`'s TTFT
  is stable to ±50 ms across turns. xAI's Responses API has cold weights
  the realtime path keeps hot.
- **Silero VAD endpointing (≈ 790 ms avg) is the single biggest cascade
  cost.** Tunable via `turn_handling={"endpointing": {"min_delay": 0.3}}`
  to drop the 500 ms minimum. Trade-off: more mid-sentence misfires.
- **xAI's per-API base latency is ~600 ms** for both LLM TTFT and TTS
  TTFB, and they run *serially*. So even with VAD at zero, cascade can't
  beat ~1.2 s of pure xAI round-trips, before any framework overhead.
- **STT duration consistently 0 ms** confirms streaming works — transcript
  arrives by the time end-of-utterance fires. If you ever see a non-zero
  number here, something is buffering instead of streaming.
- **Prompt caching is partial.** `prompt_cached_tokens` stayed at 159
  (just the system prompt) across all turns; conversation history isn't
  cached, so prompt cost grows linearly with conversation length.

**Adaptive interruption gotcha:** cascade's default
`InterruptionOptions.mode = "adaptive"` calls out to LiveKit Cloud
(`wss://agent-gateway.livekit.cloud/v1/bargein`) and returns 401 on a
self-hosted server. `agent.py` overrides to `mode="vad"` for cascade,
which routes barge-in through local Silero VAD instead. Realtime is
unaffected — xAI handles interruptions server-side.

## Connection reuse — the metric lies

Per-turn `connection_reused=False` from `RealtimeModelMetrics` is a
hardcoded default in `livekit.agents.llm.realtime`, not a measurement —
the OpenAI and xAI plugins never set it to `True`. Likewise
`session_duration` is only emitted once (on `aclose()`, for billing).

The WebSocket **is** being reused across turns within a session. Evidence:
- `_create_ws_conn()` is called once per `RealtimeSession`; `_reconnect()`
  only fires on disconnect or `max_session_duration` (default `None` = no
  recycle).
- `acquire_time=0 ms` on every turn (a fresh TLS handshake would be
  100-300 ms).
- TTFT is stable to within ±50 ms across consecutive turns.

On Ctrl-C you'll see a final `xai session closing: lifetime=Ns` line —
that's the only place real session duration shows up.

## Known quirks

- **`previous_item_id ... not found` warnings** from
  `livekit.plugins.openai` — xAI doesn't fully implement OpenAI's
  conversation-item graph. Cosmetic; turns still work.
- **`tokens=0/0`** in metrics — xAI's realtime path doesn't report token
  counts via the OpenAI-realtime event the plugin reads. Cosmetic.
- **AEC warmup** disables interruptions for 3 s after the agent starts
  speaking. Barge-in works mid-response but not on the agent's very first
  word.

## Files

```
agent.py          # LiveKit Agents worker + xAI realtime + latency logging
participant.py    # JACK ↔ LiveKit bridge (pw-jack required)
pyproject.toml    # uv/pip-installable; deps pinned to LiveKit 1.5.x line
.env.example      # XAI_API_KEY slot + local LiveKit dev creds
```

## Going lower than 1.3 s

The remaining latency lives at xAI. To beat ~1.3 s perceived on this
stack you have to swap providers — OpenAI's `gpt-realtime` and Google's
Gemini Live are both currently in the sub-500 ms TTFT range. The
LiveKit Agents framework swap is one-line (`xai.realtime.RealtimeModel`
→ `openai.realtime.RealtimeModel`); the participant side is unchanged.
