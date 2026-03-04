"""Speech Emotion Recognition via prosodic feature analysis (numpy/scipy only)."""

from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pipeline.emotion import EmotionName


@dataclass(slots=True)
class AudioEmotion:
    label: EmotionName
    arousal: float      # 0.0–1.0
    confidence: float   # 0.0–1.0


class SpeechEmotionRecognizer:
    """Estimate emotion from prosodic features of raw PCM-16 audio.

    Feature set:
    - RMS energy       → loudness / intensity
    - F0 mean + std    → pitch via frame autocorrelation
    - Speaking rate    → voice-onset density
    - Spectral centroid → brightness
    """

    def analyse(self, audio_bytes: bytes, sample_rate: int) -> AudioEmotion:
        """Analyse raw signed-16-bit little-endian PCM bytes."""
        if not audio_bytes:
            return AudioEmotion(label="neutral", arousal=0.5, confidence=0.0)

        samples = _pcm16_to_float(audio_bytes)
        if samples.size < int(sample_rate * 0.1):
            return AudioEmotion(label="neutral", arousal=0.5, confidence=0.0)

        return _compute_emotion(samples, sample_rate)

    def analyse_bytes(self, audio_bytes: bytes) -> AudioEmotion:
        """Try to decode a WAV container; return low-confidence neutral for other formats."""
        samples, sr = _try_decode_wav(audio_bytes)
        if samples is None:
            return AudioEmotion(label="neutral", arousal=0.5, confidence=0.0)
        return _compute_emotion(samples, sr)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pcm16_to_float(audio_bytes: bytes) -> np.ndarray:
    n = len(audio_bytes) // 2
    raw = struct.unpack(f"<{n}h", audio_bytes[: n * 2])
    return np.array(raw, dtype=np.float32) / 32768.0


def _try_decode_wav(audio_bytes: bytes) -> tuple[np.ndarray | None, int]:
    try:
        buf = io.BytesIO(audio_bytes)
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        return _pcm16_to_float(raw), sr
    except Exception:
        return None, 0


def _compute_emotion(samples: np.ndarray, sample_rate: int) -> AudioEmotion:
    rms = _rms_energy(samples)
    f0_mean, f0_std = _pitch_stats(samples, sample_rate)
    rate = _speaking_rate(samples, sample_rate)
    brightness = _spectral_centroid(samples, sample_rate)

    # Normalise features to [0, 1]
    energy_norm = min(rms / 0.3, 1.0)
    pitch_norm = min(f0_mean / 400.0, 1.0) if f0_mean > 0 else 0.5
    rate_norm = min(rate / 6.0, 1.0)
    brightness_norm = min(brightness / 4000.0, 1.0)

    # Arousal: high energy + high rate + high brightness → high arousal
    arousal = 0.4 * energy_norm + 0.3 * rate_norm + 0.3 * brightness_norm

    # Confidence grows with signal duration and energy level
    duration = samples.size / sample_rate
    confidence = min(duration / 2.0, 1.0) * (0.4 + 0.6 * energy_norm)

    pitch_variability = f0_std / max(f0_mean, 1.0)
    label = _map_to_emotion(arousal, pitch_norm, pitch_variability)
    return AudioEmotion(label=label, arousal=float(arousal), confidence=float(confidence))


def _rms_energy(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples ** 2)))


def _pitch_stats(samples: np.ndarray, sr: int) -> tuple[float, float]:
    """Estimate F0 median and std via frame-level autocorrelation."""
    frame_len = int(sr * 0.025)   # 25 ms frames
    hop = int(sr * 0.010)         # 10 ms hop
    min_lag = max(1, int(sr / 500))
    max_lag = int(sr / 50)
    f0_values: list[float] = []

    for start in range(0, len(samples) - frame_len, hop):
        frame = samples[start : start + frame_len]
        if _rms_energy(frame) < 0.01:
            continue
        corr = np.correlate(frame, frame, mode="full")
        corr = corr[len(corr) // 2 :]
        if max_lag >= len(corr):
            continue
        peak_idx = int(np.argmax(corr[min_lag:max_lag])) + min_lag
        if corr[peak_idx] / (corr[0] + 1e-8) > 0.4:
            f0_values.append(float(sr / peak_idx))

    if not f0_values:
        return 0.0, 0.0
    arr = np.array(f0_values)
    return float(np.median(arr)), float(np.std(arr))


def _speaking_rate(samples: np.ndarray, sr: int) -> float:
    """Estimate syllable-onset rate (onsets per second)."""
    frame_len = int(sr * 0.020)  # 20 ms
    energies = [
        _rms_energy(samples[s : s + frame_len])
        for s in range(0, len(samples) - frame_len, frame_len)
    ]
    if len(energies) < 2:
        return 0.0
    e = np.array(energies)
    threshold = e.mean() * 0.5
    onsets = int(np.sum((e[1:] > threshold) & (e[:-1] <= threshold)))
    return onsets / max(samples.size / sr, 0.1)


def _spectral_centroid(samples: np.ndarray, sr: int) -> float:
    """Return spectral centroid in Hz (brightness proxy)."""
    spec = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    total = spec.sum()
    if total < 1e-8:
        return 0.0
    return float(np.dot(freqs, spec) / total)


def _map_to_emotion(arousal: float, pitch_norm: float, pitch_variability: float) -> EmotionName:
    if arousal > 0.65:
        return "excited" if pitch_norm > 0.55 else "annoyed"
    if arousal < 0.30:
        return "playful" if pitch_norm > 0.45 else "supportive"
    # mid arousal
    if pitch_norm > 0.60 and pitch_variability > 0.15:
        return "warm"
    return "neutral"
