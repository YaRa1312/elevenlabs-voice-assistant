"""Text-to-speech synthesis for local playback and web responses."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any

import numpy as np
from elevenlabs import ElevenLabs, VoiceSettings

from config import TtsConfig
from pipeline.emotion import EmotionName

logger = logging.getLogger(__name__)

PCM_DTYPE = np.int16


@dataclass(slots=True)
class ResolvedTtsRequest:
    request: dict[str, Any]
    safe_payload: dict[str, Any]
    tagged_text: str
    model_id: str
    transport: str


class TextToSpeech:
    def __init__(self, cfg: TtsConfig, api_key: str):
        self.cfg = cfg
        self._client = ElevenLabs(api_key=api_key)
        self._playback_stream: Any | None = None

    async def speak_sentences(
        self,
        sentence_queue: asyncio.Queue[str | None],
        interrupt_event: asyncio.Event,
        emotion: EmotionName = "neutral",
    ) -> None:
        self._open_playback_stream()
        try:
            while True:
                sentence = await sentence_queue.get()
                if sentence is None:
                    break

                if interrupt_event.is_set():
                    self._drain_queue(sentence_queue)
                    break

                pcm_bytes = await asyncio.to_thread(
                    self.synthesize,
                    sentence,
                    self.cfg.output_format,
                    emotion,
                )
                if interrupt_event.is_set():
                    logger.info("TTS interrupted")
                    break
                self._play_pcm(pcm_bytes)
        finally:
            self._close_playback_stream()

    def synthesize(
        self,
        text: str,
        output_format: str | None = None,
        emotion: EmotionName = "neutral",
    ) -> bytes:
        """Generate audio bytes for the provided text using ElevenLabs."""
        resolved = self.resolve_request(text, output_format=output_format, emotion=emotion)
        return self.synthesize_resolved(resolved)

    def resolve_request(
        self,
        text: str,
        output_format: str | None = None,
        emotion: EmotionName = "neutral",
        *,
        model_id: str | None = None,
        apply_audio_tags_override: bool | None = None,
        voice_settings_override: dict[str, Any] | None = None,
        skip_emotion_heuristics: bool = False,
    ) -> ResolvedTtsRequest:
        started_at = time.perf_counter()
        resolved_emotion = (
            emotion if skip_emotion_heuristics else _resolve_delivery_emotion(text, emotion)
        )
        resolved_model_id = model_id or self._resolve_model_id(text, resolved_emotion)
        target_output_format = output_format or self.cfg.output_format
        sanitized_text = _sanitize_tts_text(text)
        use_audio_tags = (
            _model_supports_audio_tags(resolved_model_id)
            if apply_audio_tags_override is None
            else apply_audio_tags_override
        )
        tagged_text = (
            apply_audio_tags(sanitized_text, resolved_emotion)
            if use_audio_tags
            else _strip_audio_tags(sanitized_text)
        )
        voice_settings = self._voice_settings_for_emotion(
            resolved_emotion,
            overrides=voice_settings_override,
        )
        request: dict[str, Any] = {
            "text": tagged_text,
            "voice_id": self.cfg.voice_id,
            "model_id": resolved_model_id,
            "output_format": target_output_format,
            "voice_settings": voice_settings,
        }
        if self.cfg.language_code:
            request["language_code"] = self.cfg.language_code

        safe_payload = {
            "endpoint": f"/v1/text-to-speech/{self.cfg.voice_id}",
            "transport": "sdk.convert",
            "streaming": False,
            "text": tagged_text,
            "voice_id": self.cfg.voice_id,
            "model_id": resolved_model_id,
            "language_code": self.cfg.language_code,
            "output_format": target_output_format,
            "voice_settings": _voice_settings_to_dict(voice_settings),
            "emotion": resolved_emotion,
        }
        logger.info("Resolved ElevenLabs TTS payload: %s", json.dumps(safe_payload, ensure_ascii=False))
        logger.debug(
            "TTS request resolved in %.0fms | model=%s | emotion=%s",
            (time.perf_counter() - started_at) * 1000,
            resolved_model_id,
            resolved_emotion,
        )
        return ResolvedTtsRequest(
            request=request,
            safe_payload=safe_payload,
            tagged_text=tagged_text,
            model_id=resolved_model_id,
            transport="sdk.convert",
        )

    def synthesize_resolved(self, resolved: ResolvedTtsRequest) -> bytes:
        """Generate audio bytes from a previously resolved request."""
        started_at = time.perf_counter()
        chunks: list[bytes] = []
        for chunk in self._client.text_to_speech.convert(**resolved.request):
            if chunk:
                chunks.append(chunk)

        audio_bytes = b"".join(chunks)
        latency_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "TTS generated [%.0fms] %s chars | emotion=%s | model=%s",
            latency_ms,
            len(resolved.tagged_text),
            resolved.safe_payload["emotion"],
            resolved.model_id,
        )
        return audio_bytes

    def stop_playback(self) -> None:
        if self._playback_stream is None:
            return

        try:
            self._playback_stream.abort()
        except Exception:
            logger.debug("Playback abort failed", exc_info=True)
        finally:
            self._close_playback_stream()

    def _play_pcm(self, pcm_bytes: bytes) -> None:
        if self._playback_stream is None or not pcm_bytes:
            return

        audio = np.frombuffer(pcm_bytes, dtype=PCM_DTYPE).reshape(-1, 1)
        self._playback_stream.write(audio)

    def _open_playback_stream(self) -> None:
        if self._playback_stream is not None:
            return

        import sounddevice as sd

        self._playback_stream = sd.OutputStream(
            samplerate=self.cfg.playback_sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
        )
        self._playback_stream.start()

    def _close_playback_stream(self) -> None:
        if self._playback_stream is None:
            return

        try:
            self._playback_stream.stop()
        finally:
            self._playback_stream.close()
            self._playback_stream = None

    @staticmethod
    def _drain_queue(queue: asyncio.Queue[str | None]) -> None:
        while not queue.empty():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _resolve_model_id(self, text: str, emotion: EmotionName) -> str:
        if (
            self.cfg.fallback_model_id
            and len(text) >= self.cfg.long_form_char_threshold
            and emotion in {"neutral", "warm", "supportive", "serious", "calm"}
        ):
            logger.info(
                "Using fallback ElevenLabs model '%s' for long-form reply (%s chars)",
                self.cfg.fallback_model_id,
                len(text),
            )
            return self.cfg.fallback_model_id
        return self.cfg.model_id

    def _voice_settings_for_emotion(
        self,
        emotion: EmotionName,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> VoiceSettings:
        base = {
            "stability": _normalize_unit_interval("stability", self.cfg.stability),
            "similarity_boost": _normalize_unit_interval(
                "similarity_boost",
                self.cfg.similarity_boost,
            ),
            "style": _normalize_unit_interval("style", self.cfg.style),
            "speed": _normalize_speed(self.cfg.speed),
        }
        adjustments: dict[EmotionName, dict[str, float]] = {
            "neutral": {},
            "warm": {"stability": 0.04, "style": -0.06, "speed": -0.02},
            "celebratory": {"stability": -0.10, "style": 0.14, "speed": 0.05},
            "excited": {"stability": -0.12, "style": 0.16, "speed": 0.06},
            "supportive": {"stability": 0.08, "style": -0.08, "speed": -0.06},
            "playful": {"stability": -0.08, "style": 0.10, "speed": 0.03},
            "serious": {"stability": 0.14, "style": -0.20, "speed": -0.04},
            "meltdown": {"stability": -0.14, "style": 0.22, "speed": -0.04},
            "calm": {"stability": 0.18, "style": -0.18, "speed": -0.05},
            "annoyed": {"stability": -0.06, "style": 0.18, "speed": 0.02},
            "angry_shout": {"stability": -0.12, "style": 0.24, "speed": 0.08},
        }
        tuned = base | {
            key: _clamp(base[key] + delta if key != "style" else base[key] + delta)
            for key, delta in adjustments[emotion].items()
        }
        if overrides:
            for key, value in overrides.items():
                if key in {"stability", "similarity_boost", "style"}:
                    tuned[key] = _normalize_unit_interval(key, float(value))
                elif key == "speed":
                    tuned[key] = _normalize_speed(float(value))

        return VoiceSettings(
            stability=tuned["stability"],
            similarity_boost=tuned["similarity_boost"],
            style=tuned["style"],
            speed=tuned["speed"],
            use_speaker_boost=self.cfg.use_speaker_boost,
        )


def output_format_to_mime_type(output_format: str) -> str:
    if output_format.startswith("mp3_"):
        return "audio/mpeg"
    if output_format.startswith("wav_"):
        return "audio/wav"
    if output_format.startswith("opus_"):
        return "audio/ogg"
    if output_format.startswith("pcm_"):
        return "audio/L16"
    if output_format.startswith("ulaw_") or output_format.startswith("alaw_"):
        return "audio/basic"
    return "application/octet-stream"


def apply_audio_tags(text: str, emotion: EmotionName) -> str:
    cleaned = _sanitize_tts_text(text)
    if _starts_with_audio_tags(cleaned):
        return cleaned

    tags_by_emotion: dict[EmotionName, tuple[str, ...]] = {
        "neutral": (),
        "warm": ("[calm]",),
        "celebratory": ("[excited]",),
        "excited": ("[excited]",),
        "supportive": ("[calm]",),
        "playful": ("[excited]", "[laughs]"),
        "serious": ("[calm]",),
        "meltdown": ("[crying]", "[shouts]"),
        "calm": ("[calm]",),
        "annoyed": ("[annoyed]",),
        "angry_shout": ("[angry]", "[shouts]"),
    }
    tags = " ".join(tags_by_emotion[emotion]).strip()
    if not tags:
        return cleaned
    return f"{tags} {cleaned}".strip()


def _model_supports_audio_tags(model_id: str) -> bool:
    return model_id == "eleven_v3"


def _resolve_delivery_emotion(text: str, emotion: EmotionName) -> EmotionName:
    if emotion in {"meltdown", "angry_shout", "annoyed", "calm"}:
        return emotion

    normalized = text.casefold()
    has_profanity = any(stem in normalized for stem in _PROFANITY_STEMS)
    has_politeness = any(marker in normalized for marker in _POLITENESS_MARKERS)
    if has_profanity and _looks_shouty(text):
        return "angry_shout"
    if has_profanity:
        return "annoyed"
    if has_politeness:
        return "calm"
    return emotion


def _normalize_unit_interval(name: str, value: float) -> float:
    if 1.0 < value <= 100.0:
        converted = value / 100.0
        logger.warning(
            "TTS %s=%s looks like a percentage; converting to %.3f",
            name,
            value,
            converted,
        )
        value = converted
    clamped = max(0.0, min(1.0, value))
    if clamped != value:
        logger.warning("Clamping TTS %s from %.3f to %.3f", name, value, clamped)
    return clamped


def _normalize_speed(value: float) -> float:
    clamped = max(0.5, min(2.0, value))
    if clamped != value:
        logger.warning("Clamping TTS speed from %.3f to %.3f", value, clamped)
    return clamped


def _voice_settings_to_dict(settings: VoiceSettings) -> dict[str, Any]:
    return {
        "stability": settings.stability,
        "similarity_boost": settings.similarity_boost,
        "style": settings.style,
        "speed": settings.speed,
        "use_speaker_boost": settings.use_speaker_boost,
    }


def _sanitize_tts_text(text: str) -> str:
    sanitized = re.sub(r"\*[^*]+\*", "", text)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized


def _strip_audio_tags(text: str) -> str:
    return re.sub(r"\[[^\]]+\]\s*", "", text).strip()


def _starts_with_audio_tags(text: str) -> bool:
    return bool(re.match(r"^\s*(\[[^\]]+\]\s*)+", text))


def _looks_shouty(text: str) -> bool:
    uppercase = [char for char in text if char.isalpha() and char.upper() == char]
    letters = [char for char in text if char.isalpha()]
    uppercase_ratio = (len(uppercase) / len(letters)) if letters else 0.0
    return text.count("!") >= 2 or uppercase_ratio >= 0.55


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


_POLITENESS_MARKERS = ("будь ласка", "дякую", "please", "thanks", "thank you")
_PROFANITY_STEMS = ("зайоб", "нахуй", "бля", "їба", "єба", "fuck", "shit")
