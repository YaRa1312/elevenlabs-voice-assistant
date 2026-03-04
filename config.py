"""Central configuration for the voice assistant backend and local pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default

    value = value.strip()
    return value or default


def _env_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None

    value = value.strip()
    return value or None


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    value = value.strip()
    return int(value) if value else default


def _split_csv(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 30
    dtype: str = "int16"


@dataclass(slots=True)
class VadConfig:
    aggressiveness: int = 2
    silence_frames_threshold: int = 30
    voiced_frames_threshold: int = 5
    preroll_ms: int = 500


@dataclass(slots=True)
class WhisperConfig:
    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 1


@dataclass(slots=True)
class SttConfig:
    provider: Literal["elevenlabs", "whisper"] = "elevenlabs"
    model_id: str = "scribe_v2"
    language_code: str | None = "uk"
    diarize: bool = False
    tag_audio_events: bool = True
    timestamps_granularity: Literal["none", "word"] = "word"
    keyterms: tuple[str, ...] = ()
    whisper: WhisperConfig = field(default_factory=WhisperConfig)


@dataclass(slots=True)
class LlmConfig:
    model: str = field(default_factory=lambda: _env_str("OLLAMA_MODEL", "mistral:latest"))
    base_url: str = field(
        default_factory=lambda: _env_str("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    max_tokens: int = 1024
    temperature: float = 0.7
    keep_alive: str = "5m"
    system_prompt: str = (
        "You are a helpful voice assistant. Reply naturally, keep answers short, avoid markdown, "
        "answer in the user's language unless they ask otherwise, and let emotionally appropriate "
        "warmth, excitement, empathy, or celebration come through when the moment calls for it."
    )
    sentence_endings: str = ".!?;:"


@dataclass(slots=True)
class TtsConfig:
    voice_id: str = field(
        default_factory=lambda: _env_str("ELEVENLABS_VOICE_ID", "yMBZR4SLoc24wOJLWAB2")
    )
    model_id: str = field(
        default_factory=lambda: _env_str("ELEVENLABS_TTS_MODEL", "eleven_v3")
    )
    fallback_model_id: str | None = field(
        default_factory=lambda: _env_optional_str("ELEVENLABS_TTS_FALLBACK_MODEL")
        or "eleven_multilingual_v2"
    )
    output_format: str = "pcm_24000"
    web_output_format: str = field(
        default_factory=lambda: _env_str("ELEVENLABS_WEB_OUTPUT_FORMAT", "mp3_44100_128")
    )
    language_code: str | None = field(
        default_factory=lambda: _env_optional_str("ELEVENLABS_TTS_LANGUAGE_CODE")
    )
    playback_sample_rate: int = 24000
    prebuffer_chunks: int = 3
    optimize_streaming_latency: int | None = 4
    long_form_char_threshold: int = field(
        default_factory=lambda: _env_int("ELEVENLABS_TTS_LONG_FORM_THRESHOLD", 320)
    )
    stability: float = 0.28
    similarity_boost: float = 0.72
    style: float = 0.72
    speed: float = 1.0
    use_speaker_boost: bool = True


@dataclass(slots=True)
class SerConfig:
    enabled: bool = True
    confidence_threshold: float = 0.6


@dataclass(slots=True)
class ApiConfig:
    host: str = field(default_factory=lambda: _env_str("API_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _split_csv(
            "CORS_ORIGINS", "http://localhost:3000,http://localhost:8080"
        )
    )


@dataclass(slots=True)
class PipelineConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    ser: SerConfig = field(default_factory=SerConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    elevenlabs_api_key: str | None = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY"))
    tts_queue_maxsize: int = 10
    log_latency: bool = True

    def validate(self) -> None:
        if self.stt.provider == "elevenlabs" and not self.elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is required when STT provider is 'elevenlabs'.")

        if not self.elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is required for ElevenLabs TTS.")
