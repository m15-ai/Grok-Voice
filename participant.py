"""Headless LiveKit participant that bridges the RC08 USB mic/speaker to
the room the xAI agent worker is listening on, using JACK via PipeWire's
pipewire-jack shim. Same stack as Open-Claw-Livekit's pi_participant so
both projects share the JACK graph and there's only one audio idiom on
this Pi.

Run (pw-jack puts the PipeWire JACK shim in LD_LIBRARY_PATH):
    pw-jack .venv/bin/python participant.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import queue
import signal

import jack
import numpy as np
import soxr
from dotenv import load_dotenv
from livekit import rtc
from livekit.api import AccessToken, VideoGrants

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pi_participant")

ROOM = os.environ.get("LK_ROOM", "grok-voice")
IDENTITY = "pi"
TARGET_RATE = 48_000
NUM_CHANNELS = 1
FRAME_MS = 20
FRAME_SAMPLES = TARGET_RATE * FRAME_MS // 1000  # 960 @ 48k


def mint_token() -> str:
    return (
        AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(IDENTITY)
        .with_name("Pi RC08")
        .with_grants(
            VideoGrants(room_join=True, room=ROOM, can_publish=True, can_subscribe=True)
        )
        .to_jwt()
    )


class PiParticipant:
    def __init__(self):
        self.room = rtc.Room()

        try:
            self.jack_client = jack.Client("GrokVoice")
        except jack.JackError as e:
            raise SystemExit(
                f"Could not connect to JACK ({e}). Run this script under pw-jack:\n"
                "    pw-jack .venv/bin/python participant.py"
            ) from None

        # Stereo I/O ports — handles mono USB devices too (R floats or
        # mirrors L). Mirrors Kuri's pi_participant for graph consistency.
        self.in_l = self.jack_client.inports.register("mic_l")
        self.in_r = self.jack_client.inports.register("mic_r")
        self.out_l = self.jack_client.outports.register("playback_l")
        self.out_r = self.jack_client.outports.register("playback_r")
        self.jack_rate = int(self.jack_client.samplerate)

        self.audio_source = rtc.AudioSource(TARGET_RATE, NUM_CHANNELS)

        # Bridges JACK RT thread <-> asyncio. int16 byte chunks at TARGET_RATE.
        self.mic_q: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.spk_q: queue.Queue[bytes] = queue.Queue(maxsize=256)

        # Float32 carry buffers for sub-frame JACK chunks; re-chunked to
        # FRAME_SAMPLES before crossing the asyncio boundary.
        self._mic_carry = np.zeros(0, dtype=np.float32)
        self._spk_carry = np.zeros(0, dtype=np.float32)

        self._stop = asyncio.Event()
        self._playback_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # JACK process callback — RT thread, must not block.
    # ------------------------------------------------------------------
    def _jack_process(self, frames: int):
        in_l = self.in_l.get_array()
        in_r = self.in_r.get_array()
        mic_mono = ((in_l + in_r) * 0.5).astype(np.float32)
        self._mic_carry = np.concatenate((self._mic_carry, mic_mono))

        if self.jack_rate != TARGET_RATE and self._mic_carry.size:
            self._mic_carry = soxr.resample(
                self._mic_carry, self.jack_rate, TARGET_RATE
            ).astype(np.float32)

        while self._mic_carry.size >= FRAME_SAMPLES:
            chunk = self._mic_carry[:FRAME_SAMPLES]
            self._mic_carry = self._mic_carry[FRAME_SAMPLES:]
            int16 = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
            try:
                self.mic_q.put_nowait(int16.tobytes())
            except queue.Full:
                pass  # drop on starve

        out_l = self.out_l.get_array()
        out_r = self.out_r.get_array()

        while self._spk_carry.size < frames * 2 and not self.spk_q.empty():
            try:
                raw = self.spk_q.get_nowait()
            except queue.Empty:
                break
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if self.jack_rate != TARGET_RATE:
                arr = soxr.resample(arr, TARGET_RATE, self.jack_rate).astype(np.float32)
            self._spk_carry = np.concatenate((self._spk_carry, arr))

        if self._spk_carry.size >= frames:
            out_l[:] = self._spk_carry[:frames]
            out_r[:] = self._spk_carry[:frames]
            self._spk_carry = self._spk_carry[frames:]
        else:
            out_l.fill(0)
            out_r.fill(0)

    # ------------------------------------------------------------------
    async def _publish_loop(self):
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            chunk = await loop.run_in_executor(None, self.mic_q.get)
            if not chunk:
                continue
            arr = np.frombuffer(chunk, dtype=np.int16)
            frame = rtc.AudioFrame.create(TARGET_RATE, NUM_CHANNELS, FRAME_SAMPLES)
            frame.data[:] = arr
            await self.audio_source.capture_frame(frame)

    async def _playback_loop(self, track: rtc.RemoteAudioTrack):
        stream = rtc.AudioStream(
            track,
            sample_rate=TARGET_RATE,
            num_channels=NUM_CHANNELS,
            frame_size_ms=FRAME_MS,
        )
        log.info("playback bound to track %s", track.sid)
        async for ev in stream:
            try:
                self.spk_q.put_nowait(bytes(ev.frame.data))
            except queue.Full:
                log.warning("speaker queue full, dropping frame")

    # ------------------------------------------------------------------
    def _connect_jack_ports(self):
        capture_ports = [
            p.name for p in self.jack_client.get_ports(
                is_physical=True, is_output=True, is_audio=True
            )
        ]
        playback_ports = [
            p.name for p in self.jack_client.get_ports(
                is_physical=True, is_input=True, is_audio=True
            )
        ]
        # Prefer playback ports on the same device as the mic — keeps
        # HDMI from winning when a monitor is plugged in.
        if capture_ports:
            mic_prefix = capture_ports[0].split(":", 1)[0]
            matching = [p for p in playback_ports if p.startswith(mic_prefix + ":")]
            if matching:
                playback_ports = matching
        log.info("jack capture ports: %s", capture_ports)
        log.info("jack playback ports: %s", playback_ports)

        for i, dst in enumerate((self.in_l, self.in_r)):
            src = (
                capture_ports[i]
                if i < len(capture_ports)
                else (capture_ports[0] if capture_ports else None)
            )
            if src:
                try:
                    self.jack_client.connect(src, dst.name)
                    log.info("connected %s -> %s", src, dst.name)
                except jack.JackError as e:
                    log.warning("connect %s -> %s: %s", src, dst.name, e)

        for i, src in enumerate((self.out_l, self.out_r)):
            dst = (
                playback_ports[i]
                if i < len(playback_ports)
                else (playback_ports[0] if playback_ports else None)
            )
            if dst:
                try:
                    self.jack_client.connect(src.name, dst)
                    log.info("connected %s -> %s", src.name, dst)
                except jack.JackError as e:
                    log.warning("connect %s -> %s: %s", src.name, dst, e)

    # ------------------------------------------------------------------
    async def run(self):
        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        token = mint_token()

        @self.room.on("track_subscribed")
        def _on_track(track, publication, participant):
            if isinstance(track, rtc.RemoteAudioTrack):
                log.info("subscribed to %s from %s", publication.sid, participant.identity)
                if self._playback_task is None or self._playback_task.done():
                    self._playback_task = asyncio.create_task(self._playback_loop(track))

        @self.room.on("disconnected")
        def _on_disc(*_):
            log.warning("disconnected from room")
            self._stop.set()

        await self.room.connect(url, token)
        log.info("connected to %s as %s in room %s", url, IDENTITY, ROOM)

        track = rtc.LocalAudioTrack.create_audio_track("mic", self.audio_source)
        opts = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await self.room.local_participant.publish_track(track, opts)
        log.info("mic track published (source=MICROPHONE)")

        self.jack_client.set_process_callback(self._jack_process)
        self.jack_client.activate()
        self._connect_jack_ports()
        log.info("jack activated at %d Hz (target %d Hz)", self.jack_rate, TARGET_RATE)

        try:
            await asyncio.gather(self._publish_loop(), self._stop.wait())
        finally:
            try:
                self.jack_client.deactivate()
                self.jack_client.close()
            except Exception:
                pass
            if self._playback_task:
                self._playback_task.cancel()
                try:
                    await self._playback_task
                except (asyncio.CancelledError, Exception):
                    pass
            await self.room.disconnect()


async def amain():
    pi = PiParticipant()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, pi._stop.set)
    await pi.run()


if __name__ == "__main__":
    asyncio.run(amain())
