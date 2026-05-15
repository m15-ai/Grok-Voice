"""LiveKit Agents worker — runs xAI Grok either as a realtime speech-to-speech
model or as a cascaded STT + LLM + TTS chain, selectable via PIPELINE env var.

Run (after `pip install -e .`):
    PIPELINE=realtime  .venv/bin/python agent.py dev   # default
    PIPELINE=cascade   .venv/bin/python agent.py dev
"""

import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    Agent,
    AgentSession,
    AgentStateChangedEvent,
    JobContext,
    MetricsCollectedEvent,
    UserStateChangedEvent,
)
from livekit.agents.metrics import (
    EOUMetrics,
    LLMMetrics,
    RealtimeModelMetrics,
    STTMetrics,
    TTSMetrics,
    log_metrics,
)
from livekit.plugins import silero, xai
from openai.types.beta.realtime.session import TurnDetection

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("grok-voice")

PIPELINE = os.environ.get("PIPELINE", "realtime").lower()


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are Grok, a witty, helpful voice assistant running on a "
                "Raspberry Pi with a USB conference mic. Keep replies short and "
                "conversational unless asked to elaborate."
            )
        )


def _build_session() -> AgentSession:
    if PIPELINE == "realtime":
        log.info("PIPELINE=realtime  (xai.realtime.RealtimeModel, voice=Ara)")
        return AgentSession(
            llm=xai.realtime.RealtimeModel(
                voice="Eve",
                # xAI realtime only accepts server_vad (semantic_vad is
                # rejected). Tightened below xAI's defaults; raise
                # silence_duration_ms back toward 400-500 if mid-sentence
                # pauses trigger early responses.
                turn_detection=TurnDetection(
                    type="server_vad",
                    silence_duration_ms=300,
                    prefix_padding_ms=200,
                    threshold=0.5,
                ),
            ),
        )
    if PIPELINE == "cascade":
        log.info("PIPELINE=cascade  (silero VAD + xai.STT + xai.LLM + xai.TTS)")
        return AgentSession(
            vad=silero.VAD.load(),
            stt=xai.STT(),
            llm=xai.responses.LLM(),  # default model: grok-4-1-fast-non-reasoning
            tts=xai.TTS(voice="Eve"),
            # Default interruption mode is "adaptive", which calls out to
            # LiveKit Cloud (agent-gateway.livekit.cloud/v1/bargein) and
            # gets 401 on this self-hosted server. Switch to local Silero
            # VAD for barge-in instead.
            turn_handling={"interruption": {"mode": "vad"}},
        )
    raise SystemExit(
        f"PIPELINE env var must be 'realtime' or 'cascade' (got {PIPELINE!r})"
    )


async def entrypoint(ctx: JobContext):
    await ctx.connect()
    session = _build_session()

    # --- latency instrumentation ---
    # Anchor: most recent user speaking -> listening transition.
    # Endpoint: agent's next transition into "speaking".
    # Diff = perceived "stop talking -> hear Grok" latency. Works the same
    # for realtime and cascaded — the framework drives both transitions.
    turn = {"user_end": None}

    @session.on("user_state_changed")
    def _on_user(ev: UserStateChangedEvent):
        log.info("user: %s -> %s", ev.old_state, ev.new_state)
        if ev.old_state == "speaking" and ev.new_state == "listening":
            turn["user_end"] = ev.created_at

    @session.on("agent_state_changed")
    def _on_agent(ev: AgentStateChangedEvent):
        log.info("agent: %s -> %s", ev.old_state, ev.new_state)
        if ev.new_state == "speaking" and turn["user_end"] is not None:
            dt_ms = (ev.created_at - turn["user_end"]) * 1000
            log.info("perceived latency (user_end -> agent_speak): %.0f ms", dt_ms)
            turn["user_end"] = None

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        m = ev.metrics
        log_metrics(m)
        # --- realtime ---
        if isinstance(m, RealtimeModelMetrics):
            if m.request_id == "session_close":
                log.info("xai session closing: lifetime=%.1fs", m.session_duration)
            else:
                log.info(
                    "rt  ttft=%.0fms duration=%.0fms acquire=%.0fms tokens=%d/%d",
                    m.ttft * 1000, m.duration * 1000, m.acquire_time * 1000,
                    m.input_tokens, m.output_tokens,
                )
        # --- cascade pieces ---
        elif isinstance(m, EOUMetrics):
            log.info(
                "eou  end_of_utterance=%.0fms transcription=%.0fms",
                m.end_of_utterance_delay * 1000, m.transcription_delay * 1000,
            )
        elif isinstance(m, STTMetrics):
            log.info(
                "stt  duration=%.0fms audio=%.0fms streamed=%s",
                m.duration * 1000, m.audio_duration * 1000, m.streamed,
            )
        elif isinstance(m, LLMMetrics):
            log.info(
                "llm  ttft=%.0fms duration=%.0fms tps=%.1f tokens=%d/%d",
                m.ttft * 1000, m.duration * 1000, m.tokens_per_second,
                m.prompt_tokens, m.completion_tokens,
            )
        elif isinstance(m, TTSMetrics):
            log.info(
                "tts  ttfb=%.0fms duration=%.0fms audio=%.0fms chars=%d",
                m.ttfb * 1000, m.duration * 1000, m.audio_duration * 1000,
                m.characters_count,
            )

    await session.start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
