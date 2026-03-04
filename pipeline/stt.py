"""Speech-to-text backends for microphone and uploaded audio."""

from __future__ import annotations

import io
import logging
import time
import wave
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from elevenlabs.client import ElevenLabs

from config import SttConfig

if TYPE_CHECKING:
    from pipeline.vad import Utterance

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TranscriptWord:
    text: str
    start: float | None = None
    end: float | None = None
    type: str | None = None
    speaker_id: str | None = None


@dataclass(slots=True)
class Transcript:
    text: str
    latency_ms: float
    language_code: str | None = None
    words: list[TranscriptWord] = field(default_factory=list)
    audio_events: tuple[str, ...] = ()


class SttBackend(Protocol):
    def transcribe(self, utterance: Utterance) -> Transcript | None:
        ...

    def transcribe_bytes(self, audio_bytes: bytes, filename: str) -> Transcript | None:
        ...


class SpeechToText:
    def __init__(self, cfg: SttConfig, elevenlabs_api_key: str | None):
        self.cfg = cfg

        if cfg.provider == "elevenlabs":
            if not elevenlabs_api_key:
                raise ValueError("ELEVENLABS_API_KEY is required for ElevenLabs STT.")
            self._backend: SttBackend = ElevenLabsSpeechToText(cfg, elevenlabs_api_key)
        else:
            self._backend = WhisperSpeechToText(cfg)

    def transcribe(self, utterance: Utterance) -> Transcript | None:
        return self._backend.transcribe(utterance)

    def transcribe_bytes(self, audio_bytes: bytes, filename: str = "utterance.wav") -> Transcript | None:
        return self._backend.transcribe_bytes(audio_bytes, filename)


class ElevenLabsSpeechToText:
    def __init__(self, cfg: SttConfig, api_key: str):
        self.cfg = cfg
        self._client = ElevenLabs(api_key=api_key)
        logger.info("Using ElevenLabs STT backend with model '%s'", cfg.model_id)

    def transcribe(self, utterance: Utterance) -> Transcript | None:
        return self._transcribe_file(_utterance_to_wav(utterance))

    def transcribe_bytes(self, audio_bytes: bytes, filename: str) -> Transcript | None:
        file_obj = _NamedBytesIO(audio_bytes)
        file_obj.name = filename or "utterance.bin"
        return self._transcribe_file(file_obj)

    def _transcribe_file(self, file_obj: io.BytesIO) -> Transcript | None:
        started_at = time.perf_counter()

        kwargs: dict[str, object] = {"file": file_obj, "model_id": self.cfg.model_id}
        if self.cfg.language_code:
            kwargs["language_code"] = self.cfg.language_code
        if self.cfg.diarize:
            kwargs["diarize"] = True
        if self.cfg.tag_audio_events:
            kwargs["tag_audio_events"] = True
        if self.cfg.timestamps_granularity != "none":
            kwargs["timestamps_granularity"] = self.cfg.timestamps_granularity
        if self.cfg.keyterms:
            kwargs["keyterms"] = list(self.cfg.keyterms)

        result = self._client.speech_to_text.convert(**kwargs)

        text = (getattr(result, "text", None) or getattr(result, "transcript", None) or "").strip()
        if not text:
            logger.debug("ElevenLabs STT returned an empty transcript")
            return None

        latency_ms = (time.perf_counter() - started_at) * 1000
        transcript = Transcript(
            text=text,
            latency_ms=latency_ms,
            language_code=getattr(result, "language_code", None),
            words=_extract_words(getattr(result, "words", None)),
            audio_events=_extract_audio_events(getattr(result, "words", None)),
        )
        logger.info("STT [%.0fms]: %s", latency_ms, transcript.text)
        return transcript


class WhisperSpeechToText:
    def __init__(self, cfg: SttConfig):
        whisper_cfg = cfg.whisper
        logger.info(
            "Loading faster-whisper model '%s' on %s (%s)",
            whisper_cfg.model_size,
            whisper_cfg.device,
            whisper_cfg.compute_type,
        )
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self._model = WhisperModel(
            whisper_cfg.model_size,
            device=whisper_cfg.device,
            compute_type=whisper_cfg.compute_type,
        )
        self._warmup()
        logger.info("Whisper STT backend ready")

    def transcribe(self, utterance: Utterance) -> Transcript | None:
        import numpy as np

        started_at = time.perf_counter()
        audio = np.frombuffer(utterance.audio, dtype=np.int16).astype(np.float32) / 32768.0
        return self._transcribe_audio_array(audio, started_at)

    def transcribe_bytes(self, audio_bytes: bytes, filename: str) -> Transcript | None:
        raise NotImplementedError(
            "Uploaded file transcription is only supported with the ElevenLabs STT backend."
        )

    def _transcribe_audio_array(self, audio, started_at: float) -> Transcript | None:
        segments, _ = self._model.transcribe(
            audio,
            language=self.cfg.language_code,
            beam_size=self.cfg.whisper.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            logger.debug("Whisper STT returned an empty transcript")
            return None

        latency_ms = (time.perf_counter() - started_at) * 1000
        transcript = Transcript(text=text, latency_ms=latency_ms, language_code=self.cfg.language_code)
        logger.info("STT [%.0fms]: %s", latency_ms, transcript.text)
        return transcript

    def _warmup(self) -> None:
        import numpy as np

        silence = np.zeros(16000, dtype=np.float32)
        list(self._model.transcribe(silence, beam_size=1)[0])


class _NamedBytesIO(io.BytesIO):
    name = "utterance.wav"


def _utterance_to_wav(utterance: Utterance) -> io.BytesIO:
    buffer = _NamedBytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(utterance.sample_rate)
        wav_file.writeframes(utterance.audio)

    buffer.seek(0)
    return buffer


def _extract_words(raw_words: object) -> list[TranscriptWord]:
    if not raw_words:
        return []

    words: list[TranscriptWord] = []
    for item in raw_words:
        words.append(
            TranscriptWord(
                text=str(getattr(item, "text", "")),
                start=getattr(item, "start", None),
                end=getattr(item, "end", None),
                type=getattr(item, "type", None),
                speaker_id=getattr(item, "speaker_id", None),
            )
        )
    return words


def _extract_audio_events(raw_words: object) -> tuple[str, ...]:
    if not raw_words:
        return ()

    events: list[str] = []
    for item in raw_words:
        if getattr(item, "type", None) != "audio_event":
            continue

        text = str(getattr(item, "text", "")).strip()
        if text:
            events.append(text)

    return tuple(events)
