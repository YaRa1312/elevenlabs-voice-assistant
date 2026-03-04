"""Voice activity detection backed by webrtcvad."""

from __future__ import annotations

import asyncio
import collections
import logging
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import webrtcvad

from config import AudioConfig, VadConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Utterance:
    audio: bytes
    sample_rate: int


class VoiceActivityDetector:
    """Capture microphone audio and emit speech start/end events."""

    def __init__(self, audio_cfg: AudioConfig, vad_cfg: VadConfig):
        self.audio_cfg = audio_cfg
        self.vad_cfg = vad_cfg
        self._vad = webrtcvad.Vad(vad_cfg.aggressiveness)
        self._frame_bytes = int(audio_cfg.sample_rate * audio_cfg.chunk_ms / 1000 * 2)
        ring_size = max(1, int(vad_cfg.preroll_ms / audio_cfg.chunk_ms))
        self._ring = collections.deque(maxlen=ring_size)
        self._utterance_queue: asyncio.Queue[Utterance | None] = asyncio.Queue()
        self._speech_start_queue: asyncio.Queue[bool | None] = asyncio.Queue()

    async def run(self, stop_event: asyncio.Event) -> None:
        loop = asyncio.get_running_loop()
        state = {
            "in_speech": False,
            "voiced": 0,
            "silent": 0,
            "buffer": [],
        }

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            del frames, time_info
            if status:
                logger.warning("sounddevice status: %s", status)

            pcm = indata.reshape(-1).astype(np.int16).tobytes()
            for offset in range(0, len(pcm), self._frame_bytes):
                frame = pcm[offset : offset + self._frame_bytes]
                if len(frame) < self._frame_bytes:
                    break

                is_speech = self._vad.is_speech(frame, self.audio_cfg.sample_rate)
                self._ring.append(frame)

                if not state["in_speech"]:
                    if not is_speech:
                        state["voiced"] = 0
                        continue

                    state["voiced"] += 1
                    if state["voiced"] < self.vad_cfg.voiced_frames_threshold:
                        continue

                    state["in_speech"] = True
                    state["silent"] = 0
                    state["buffer"] = list(self._ring)
                    loop.call_soon_threadsafe(self._speech_start_queue.put_nowait, True)
                    logger.debug("Speech started")
                    continue

                state["buffer"].append(frame)
                if is_speech:
                    state["silent"] = 0
                    continue

                state["silent"] += 1
                if state["silent"] < self.vad_cfg.silence_frames_threshold:
                    continue

                audio = b"".join(state["buffer"])
                utterance = Utterance(audio=audio, sample_rate=self.audio_cfg.sample_rate)
                loop.call_soon_threadsafe(self._utterance_queue.put_nowait, utterance)
                logger.debug("Utterance queued: %d bytes", len(audio))
                state["in_speech"] = False
                state["voiced"] = 0
                state["silent"] = 0
                state["buffer"] = []

        with sd.InputStream(
            samplerate=self.audio_cfg.sample_rate,
            channels=self.audio_cfg.channels,
            dtype=self.audio_cfg.dtype,
            blocksize=self._frame_bytes // 2,
            callback=callback,
        ):
            logger.info("Microphone open. Listening...")
            await stop_event.wait()

        await self._utterance_queue.put(None)
        await self._speech_start_queue.put(None)

    async def next_utterance(self) -> Utterance | None:
        return await self._utterance_queue.get()

    async def wait_for_speech_start(self) -> bool:
        event = await self._speech_start_queue.get()
        return bool(event)
