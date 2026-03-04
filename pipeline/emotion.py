"""Helpers for inferring and applying emotional tone across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Iterable, Literal

if TYPE_CHECKING:
    from pipeline.ser import AudioEmotion

EmotionName = Literal[
    "neutral",
    "warm",
    "celebratory",
    "excited",
    "supportive",
    "playful",
    "serious",
    "calm",
    "annoyed",
    "angry_shout",
]


@dataclass(slots=True)
class EmotionContext:
    tone: EmotionName       # reply tone (after conversational mapping)
    llm_instruction: str
    source: str


def infer_emotion_context(
    user_text: str,
    audio_events: Iterable[str] = (),
    audio_emotion: AudioEmotion | None = None,
) -> EmotionContext:
    user_tone, source = _infer_tone(user_text, audio_events, audio_emotion)
    reply_tone = _conversational_reply_tone(user_tone)
    audio_tone_for_prefix = (
        user_tone
        if audio_emotion is not None and audio_emotion.confidence >= 0.6
        else None
    )
    return EmotionContext(
        tone=reply_tone,
        llm_instruction=_instruction_for_tone(reply_tone, audio_tone_for_prefix),
        source=source,
    )


def select_reply_emotion(
    user_text: str,
    assistant_text: str,
    audio_events: Iterable[str] = (),
    audio_emotion: AudioEmotion | None = None,
) -> EmotionName:
    user_tone, _ = _infer_tone(user_text, audio_events, audio_emotion)
    return _conversational_reply_tone(user_tone)


def _conversational_reply_tone(user_tone: EmotionName) -> EmotionName:
    """Map what the user feels to an appropriate assistant response emotion."""
    mapping: dict[EmotionName, EmotionName] = {
        "angry_shout": "calm",
        "annoyed": "calm",
        "supportive": "supportive",
        "excited": "celebratory",
        "celebratory": "celebratory",
        "playful": "playful",
        "serious": "serious",
        "neutral": "warm",
        "warm": "warm",
        "calm": "warm",
    }
    return mapping.get(user_tone, "warm")


def _infer_tone(
    user_text: str,
    audio_events: Iterable[str],
    audio_emotion: AudioEmotion | None = None,
) -> tuple[EmotionName, str]:
    # Audio emotion takes precedence when confidence is sufficient
    if audio_emotion is not None and audio_emotion.confidence >= 0.6:
        return audio_emotion.label, "audio-emotion"

    normalized = _normalize_text_for_matching(user_text)
    events = " ".join(_normalize_text_for_matching(event) for event in audio_events)

    if _contains_any(normalized, _PROFANITY_STEMS):
        if _looks_shouty(user_text):
            return "angry_shout", "aggressive-cue"
        return "annoyed", "aggressive-cue"

    if _contains_any(normalized, _POLITENESS_MARKERS):
        return "calm", "calm-cue"

    if _contains_any(normalized, _CELEBRATORY_MARKERS) or _contains_any(
        events,
        ("applause", "cheer", "clap", "celebrat"),
    ):
        return "celebratory", "celebratory-cue"

    if _contains_any(normalized, _SUPPORTIVE_MARKERS) or _contains_any(
        events,
        ("cry", "sob", "sigh"),
    ):
        return "supportive", "supportive-cue"

    if _contains_any(normalized, _PLAYFUL_MARKERS) or _contains_any(
        events,
        ("laughter", "giggle", "laugh"),
    ):
        return "playful", "playful-cue"

    if _contains_any(normalized, _SERIOUS_MARKERS):
        return "serious", "serious-cue"

    if _contains_any(normalized, _EXCITED_MARKERS) or "!" in user_text:
        return "excited", "excited-cue"

    # Low-confidence audio emotion used as secondary signal
    if audio_emotion is not None and audio_emotion.confidence > 0:
        return audio_emotion.label, "audio-emotion-secondary"

    if _contains_any(normalized, _WARM_MARKERS):
        return "warm", "warm-default"

    return "neutral", "neutral-default"


def _instruction_for_tone(
    reply_tone: EmotionName,
    user_audio_tone: EmotionName | None = None,
) -> str:
    prefix = (
        f"The user sounds {user_audio_tone} (from voice analysis). "
        if user_audio_tone is not None
        else ""
    )
    instructions: dict[EmotionName, str] = {
        "neutral": (
            "Stay natural, concise, and lightly warm. Do not sound flat, but do not force emotion."
        ),
        "warm": (
            "Answer with gentle warmth and encouragement. Sound human and friendly without becoming verbose."
        ),
        "celebratory": (
            "Answer with warm celebration and sincere enthusiasm. A short exclamation is fine when natural."
        ),
        "excited": (
            "Answer with energetic delight and positive momentum. Let surprise or excitement be audible, "
            "but avoid sounding theatrical."
        ),
        "supportive": (
            "Answer with empathy, reassurance, and calm support. Sound caring and steady."
        ),
        "playful": (
            "Answer lightly and playfully where appropriate, while still being helpful and clear."
        ),
        "serious": (
            "Answer in a composed, grounded, confident tone. Be calm, direct, and clear."
        ),
        "calm": (
            "Answer calmly and clearly. Keep the delivery polite, steady, and reassuring."
        ),
        "annoyed": (
            "Answer with restrained irritation and firm boundaries, but do not become abusive."
        ),
        "angry_shout": (
            "Answer with sharp, emotionally charged intensity. Sound angry or loudly frustrated, "
            "but do not become abusive."
        ),
    }
    return prefix + instructions[reply_tone]


def _contains_any(text: str, candidates: Iterable[str]) -> bool:
    return any(candidate in text for candidate in candidates)


def _normalize_text_for_matching(text: str) -> str:
    normalized = text.casefold()
    normalized = normalized.replace("\u2019", "'").replace("\u02bc", "'").replace("`", "'")
    normalized = re.sub(r"[^\w\s\[\]]+", " ", normalized)
    return " ".join(normalized.split())


def _looks_shouty(text: str) -> bool:
    uppercase = [char for char in text if char.isalpha() and char.upper() == char]
    letters = [char for char in text if char.isalpha()]
    uppercase_ratio = (len(uppercase) / len(letters)) if letters else 0.0
    return text.count("!") >= 2 or uppercase_ratio >= 0.55


_PROFANITY_STEMS = (
    "\u0437\u0430\u0439\u043e\u0431",
    "\u043d\u0430\u0445\u0443\u0439",
    "\u0431\u043b\u044f",
    "\u0457\u0431\u0430",
    "\u0454\u0431\u0430",
    "fuck",
    "shit",
)
_POLITENESS_MARKERS = (
    "\u0431\u0443\u0434\u044c \u043b\u0430\u0441\u043a\u0430",
    "\u0434\u044f\u043a\u0443\u044e",
    "please",
    "thanks",
    "thank you",
)
_CELEBRATORY_MARKERS = (
    "\u043f\u0440\u0438\u0432\u0456\u0442\u0430\u0439",
    "\u0437\u0430\u0432\u0435\u0440\u0448",
    "\u043c\u043e\u043b\u043e\u0434\u0435\u0446\u044c",
    "\u0441\u0432\u044f\u0442",
    "\u0443\u0440\u0430",
    "\u043e\u0433\u043e",
    "\u0432\u0430\u0443",
    "congrat",
    "celebrat",
    "amazing",
)
_SUPPORTIVE_MARKERS = (
    "\u043f\u0456\u0434\u0442\u0440\u0438\u043c",
    "\u0437\u0430\u0441\u043f\u043e\u043a\u043e\u0439",
    "\u043f\u0435\u0440\u0435\u0436\u0438\u0432\u0430",
    "\u0441\u0443\u043c\u043d\u043e",
    "\u0441\u0442\u0440\u0430\u0448\u043d\u043e",
    "\u0431\u043e\u043b\u044f\u0447\u0435",
    "help me",
    "worried",
    "sad",
    "anxious",
)
_PLAYFUL_MARKERS = (
    "\u0436\u0430\u0440\u0442",
    "\u0441\u043c\u0456\u0448",
    "\u0445\u0430 \u0445\u0430",
    "\u0445\u0430\u0445\u0430",
    "funny",
    "joke",
    "playful",
)
_SERIOUS_MARKERS = (
    "\u0442\u0435\u0440\u043c\u0456\u043d\u043e\u0432\u043e",
    "\u0441\u0435\u0440\u0439\u043e\u0437\u043d\u043e",
    "\u0443\u0432\u0430\u0436\u043d\u043e",
    "\u043f\u043e\u043c\u0438\u043b\u043a\u0430",
    "\u043a\u0440\u0438\u0442\u0438\u0447\u043d\u043e",
    "urgent",
    "serious",
    "critical",
    "incident",
)
_EXCITED_MARKERS = (
    "\u043d\u0435\u0439\u043c\u043e\u0432\u0456\u0440\u043d\u043e",
    "\u043d\u0435\u0441\u043f\u043e\u0434\u0456\u0432\u0430\u043d\u043e",
    "\u0437\u0434\u0438\u0432",
    "wow",
    "surpris",
    "excited",
)
_WARM_MARKERS = (
    "\u043f\u043e\u044f\u0441\u043d\u0438",
    "\u0434\u043e\u043f\u043e\u043c\u043e\u0436\u0438",
    "hello",
    "\u043f\u0440\u0438\u0432\u0456\u0442",
)
