"""HTTP backend for browser-based interaction with ElevenLabs and Ollama."""

from __future__ import annotations

import asyncio
import base64
import logging
import uuid
from dataclasses import dataclass

import httpx
from fastapi.applications import FastAPI
from fastapi.datastructures import UploadFile
from fastapi.exceptions import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.param_functions import File, Form
from pydantic import BaseModel, Field

from config import PipelineConfig
from pipeline.emotion import infer_emotion_context, select_reply_emotion
from pipeline.llm import LlmProcessor
from pipeline.ser import SpeechEmotionRecognizer
from pipeline.stt import SpeechToText
from pipeline.tts import TextToSpeech, output_format_to_mime_type

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    session_id: str | None = None


class SessionResetRequest(BaseModel):
    session_id: str


class TurnResponse(BaseModel):
    session_id: str
    user_text: str
    assistant_text: str
    audio_base64: str
    audio_mime_type: str
    emotion: str | None = None
    llm_latency_ms: float | None = None
    stt_latency_ms: float | None = None
    warning: str | None = None


class HealthResponse(BaseModel):
    status: str
    ollama_base_url: str
    ollama_model: str


@dataclass(slots=True)
class AppState:
    cfg: PipelineConfig
    stt: SpeechToText
    tts: TextToSpeech
    ser: SpeechEmotionRecognizer
    sessions: dict[str, LlmProcessor]


def create_app() -> FastAPI:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    cfg = PipelineConfig()
    cfg.validate()

    app = FastAPI(title="ElevenLabs Voice Assistant API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.api.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.data = AppState(
        cfg=cfg,
        stt=SpeechToText(cfg.stt, cfg.elevenlabs_api_key),
        tts=TextToSpeech(cfg.tts, cfg.elevenlabs_api_key or ""),
        ser=SpeechEmotionRecognizer(),
        sessions={},
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            ollama_base_url=cfg.llm.base_url,
            ollama_model=cfg.llm.model,
        )

    @app.post("/api/chat", response_model=TurnResponse)
    async def chat(payload: ChatRequest) -> TurnResponse:
        session_id = payload.session_id or _new_session_id()
        user_text = payload.message.strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="message must not be empty")

        state = _get_state(app)
        llm = _get_session_llm(state, session_id)

        try:
            emotion_context = infer_emotion_context(user_text)
            llm_response = await llm.generate_response(
                user_text,
                instruction=emotion_context.llm_instruction,
            )
            assistant_text = llm_response.text
            reply_emotion = select_reply_emotion(user_text, assistant_text)
            llm_latency_ms = llm_response.latency_ms
            audio_bytes, warning = await asyncio.to_thread(
                _synthesize_reply,
                state,
                assistant_text,
                reply_emotion,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Backend chat processing failed")
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return TurnResponse(
            session_id=session_id,
            user_text=user_text,
            assistant_text=assistant_text,
            audio_base64=base64.b64encode(audio_bytes).decode("ascii"),
            audio_mime_type=(
                output_format_to_mime_type(state.cfg.tts.web_output_format) if audio_bytes else ""
            ),
            emotion=reply_emotion,
            llm_latency_ms=llm_latency_ms,
            warning=warning,
        )

    @app.post("/api/voice-turn", response_model=TurnResponse)
    async def voice_turn(
        audio: UploadFile = File(...),
        session_id: str | None = Form(default=None),
    ) -> TurnResponse:
        state = _get_state(app)
        active_session_id = session_id or _new_session_id()
        llm = _get_session_llm(state, active_session_id)

        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="audio upload is empty")

        try:
            transcript = await asyncio.to_thread(
                state.stt.transcribe_bytes,
                audio_bytes,
                audio.filename or "recording.webm",
            )
            if transcript is None:
                raise HTTPException(status_code=422, detail="speech could not be transcribed")

            audio_emotion = await asyncio.to_thread(state.ser.analyse_bytes, audio_bytes)
            emotion_context = infer_emotion_context(
                transcript.text, transcript.audio_events, audio_emotion
            )
            llm_response = await llm.generate_response(
                transcript.text,
                instruction=emotion_context.llm_instruction,
            )
            assistant_text = llm_response.text
            reply_emotion = select_reply_emotion(
                transcript.text,
                assistant_text,
                transcript.audio_events,
                audio_emotion,
            )
            llm_latency_ms = llm_response.latency_ms
            reply_audio, warning = await asyncio.to_thread(
                _synthesize_reply,
                state,
                assistant_text,
                reply_emotion,
            )
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Backend voice turn failed")
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return TurnResponse(
            session_id=active_session_id,
            user_text=transcript.text,
            assistant_text=assistant_text,
            audio_base64=base64.b64encode(reply_audio).decode("ascii"),
            audio_mime_type=(
                output_format_to_mime_type(state.cfg.tts.web_output_format) if reply_audio else ""
            ),
            emotion=reply_emotion,
            llm_latency_ms=llm_latency_ms,
            stt_latency_ms=transcript.latency_ms,
            warning=warning,
        )

    @app.post("/api/session/reset")
    async def reset_session(payload: SessionResetRequest) -> dict[str, str]:
        state = _get_state(app)
        llm = state.sessions.pop(payload.session_id, None)
        if llm is not None:
            llm.clear_history()
        return {"status": "ok"}

    return app


def _get_state(app: FastAPI) -> AppState:
    return app.state.data  # type: ignore[return-value]


def _get_session_llm(state: AppState, session_id: str) -> LlmProcessor:
    llm = state.sessions.get(session_id)
    if llm is None:
        llm = LlmProcessor(state.cfg.llm)
        state.sessions[session_id] = llm
    return llm


def _new_session_id() -> str:
    return uuid.uuid4().hex


def _synthesize_reply(state: AppState, text: str, emotion: str) -> tuple[bytes, str | None]:
    try:
        return state.tts.synthesize(text, state.cfg.tts.web_output_format, emotion=emotion), None
    except Exception as exc:
        logger.warning("TTS synthesis unavailable; returning text-only response: %s", exc)
        return b"", str(exc)


app = create_app()
