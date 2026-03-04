"""Pipeline coordinator for VAD, STT, LLM, and TTS."""

from __future__ import annotations

import asyncio
import logging
import time

from config import PipelineConfig
from pipeline.emotion import EmotionName, infer_emotion_context
from pipeline.llm import LlmProcessor
from pipeline.ser import SpeechEmotionRecognizer
from pipeline.stt import SpeechToText
from pipeline.tts import TextToSpeech
from pipeline.vad import VoiceActivityDetector

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.vad = VoiceActivityDetector(cfg.audio, cfg.vad)
        self.stt = SpeechToText(cfg.stt, cfg.elevenlabs_api_key)
        self.llm = LlmProcessor(cfg.llm)
        self.tts = TextToSpeech(cfg.tts, cfg.elevenlabs_api_key or "")
        self.ser = SpeechEmotionRecognizer()

        self._stop_event = asyncio.Event()
        self._interrupt_event = asyncio.Event()
        self._response_task: asyncio.Task[None] | None = None
        self._is_speaking = False

    async def run(self) -> None:
        logger.info("Voice assistant ready")
        print("\nListening... Press Ctrl+C to stop.\n")

        vad_task = asyncio.create_task(self.vad.run(self._stop_event))
        utterance_task = asyncio.create_task(self.vad.next_utterance())
        speech_start_task = asyncio.create_task(self.vad.wait_for_speech_start())

        try:
            while True:
                wait_set: set[asyncio.Task] = {utterance_task, speech_start_task}
                if self._response_task is not None:
                    wait_set.add(self._response_task)

                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)

                if speech_start_task in done:
                    speech_started = speech_start_task.result()
                    speech_start_task = asyncio.create_task(self.vad.wait_for_speech_start())

                    if not speech_started:
                        break

                    if self._is_speaking:
                        logger.info("Interruption detected - stopping current response")
                        await self._interrupt_response()

                if self._response_task is not None and self._response_task in done:
                    await self._finish_response_task()

                if utterance_task in done:
                    utterance = utterance_task.result()
                    utterance_task = asyncio.create_task(self.vad.next_utterance())

                    if utterance is None:
                        break

                    transcript = await asyncio.to_thread(self.stt.transcribe, utterance)
                    if transcript is None:
                        continue

                    print(f"You: {transcript.text}")
                    audio_emotion = await asyncio.to_thread(
                        self.ser.analyse, utterance.audio, utterance.sample_rate
                    )
                    emotion_context = infer_emotion_context(
                        transcript.text, transcript.audio_events, audio_emotion
                    )
                    self._response_task = asyncio.create_task(
                        self._respond(
                            transcript.text,
                            emotion_context.llm_instruction,
                            emotion_context.tone,
                        )
                    )

        finally:
            self._stop_event.set()
            await self._interrupt_response()
            await self._cancel_task(utterance_task)
            await self._cancel_task(speech_start_task)
            await vad_task
            logger.info("Orchestrator stopped")

    def stop(self) -> None:
        self._stop_event.set()
        self._interrupt_event.set()
        self.tts.stop_playback()

    async def _respond(
        self,
        user_text: str,
        llm_instruction: str | None,
        reply_emotion: EmotionName,
    ) -> None:
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self.cfg.tts_queue_maxsize)
        self._interrupt_event.clear()
        self._is_speaking = True
        started_at = time.perf_counter()

        llm_task = asyncio.create_task(
            self.llm.stream_response(
                user_text,
                sentence_queue,
                self._interrupt_event,
                instruction=llm_instruction,
            )
        )
        tts_task = asyncio.create_task(
            self.tts.speak_sentences(
                sentence_queue,
                self._interrupt_event,
                emotion=reply_emotion,
            )
        )

        try:
            await asyncio.gather(llm_task, tts_task)
        finally:
            self._is_speaking = False
            if self.cfg.log_latency:
                total_ms = (time.perf_counter() - started_at) * 1000
                logger.info("Turn total latency: %.0fms", total_ms)

    async def _interrupt_response(self) -> None:
        if self._response_task is None:
            self._interrupt_event.clear()
            self._is_speaking = False
            return

        self._interrupt_event.set()
        self.tts.stop_playback()
        await self._finish_response_task()
        self._interrupt_event.clear()

    async def _finish_response_task(self) -> None:
        if self._response_task is None:
            return

        task = self._response_task
        self._response_task = None
        try:
            await task
        except asyncio.CancelledError:
            logger.info("Response task cancelled")
        except Exception:
            logger.exception("Response pipeline failed")
        finally:
            self._is_speaking = False

    @staticmethod
    async def _cancel_task(task: asyncio.Task) -> None:
        if task.done():
            return

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
