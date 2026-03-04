"""Ollama integration for sentence-streaming and full-response generation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass

import httpx

from config import LlmConfig

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"(?<=[.!?;:])\s+")


@dataclass(slots=True)
class LlmResponse:
    text: str
    latency_ms: float
    ttft_ms: float | None = None


class LlmProcessor:
    def __init__(self, cfg: LlmConfig):
        self.cfg = cfg
        self._history: deque[dict[str, str]] = deque(maxlen=20)
        self._endpoint = _ollama_chat_endpoint(cfg.base_url)
        logger.info("Using Ollama model '%s' via %s", cfg.model, self._endpoint)

    async def stream_response(
        self,
        user_text: str,
        sentence_queue: asyncio.Queue[str | None],
        interrupt_event: asyncio.Event,
        instruction: str | None = None,
    ) -> None:
        """Stream Ollama output into sentence_queue until completion or interruption."""
        try:
            response = await self._generate(user_text, interrupt_event, sentence_queue, instruction)
            if response.text and not interrupt_event.is_set():
                self._history.append({"role": "assistant", "content": response.text})
        finally:
            await sentence_queue.put(None)

    async def generate_response(self, user_text: str, instruction: str | None = None) -> LlmResponse:
        """Generate a full assistant response for HTTP-style request/response flows."""
        response = await self._generate(user_text, asyncio.Event(), None, instruction)
        if response.text:
            self._history.append({"role": "assistant", "content": response.text})
        return response

    def clear_history(self) -> None:
        self._history.clear()

    def record_turn(self, user_text: str, assistant_text: str) -> None:
        self._history.append({"role": "user", "content": user_text})
        if assistant_text:
            self._history.append({"role": "assistant", "content": assistant_text})

    async def _generate(
        self,
        user_text: str,
        interrupt_event: asyncio.Event,
        sentence_queue: asyncio.Queue[str | None] | None,
        instruction: str | None,
    ) -> LlmResponse:
        self._history.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": self.cfg.system_prompt}]
        if instruction:
            messages.append({"role": "system", "content": instruction})
        messages.extend(self._history)

        started_at = time.perf_counter()
        first_token = True
        ttft_ms: float | None = None
        buffer = ""
        full_response = ""

        payload = {
            "model": self.cfg.model,
            "stream": True,
            "keep_alive": self.cfg.keep_alive,
            "messages": messages,
            "options": {
                "temperature": self.cfg.temperature,
                "num_predict": self.cfg.max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", self._endpoint, json=payload) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if interrupt_event.is_set():
                            logger.info("LLM interrupted by user speech")
                            break

                        if not line:
                            continue

                        chunk = json.loads(line)
                        if chunk.get("done"):
                            break

                        text_delta = ((chunk.get("message") or {}).get("content") or "")
                        if not text_delta:
                            continue

                        if first_token:
                            ttft_ms = (time.perf_counter() - started_at) * 1000
                            logger.info("LLM TTFT: %.0fms", ttft_ms)
                            first_token = False

                        buffer += text_delta
                        full_response += text_delta

                        if sentence_queue is not None:
                            await self._flush_sentences(buffer, sentence_queue)
                            buffer = _tail_fragment(buffer)

            if sentence_queue is not None:
                remaining = buffer.strip()
                if remaining and not interrupt_event.is_set():
                    await sentence_queue.put(remaining)

            total_ms = (time.perf_counter() - started_at) * 1000
            logger.info("LLM total: %.0fms | response: %s", total_ms, full_response[:80])
            return LlmResponse(text=full_response.strip(), latency_ms=total_ms, ttft_ms=ttft_ms)

        except asyncio.CancelledError:
            logger.info("LLM task cancelled")
            raise
        except httpx.HTTPError:
            logger.exception("Ollama request failed")
            raise

    async def _flush_sentences(
        self,
        buffer: str,
        sentence_queue: asyncio.Queue[str | None],
    ) -> None:
        sentences = _SENTENCE_RE.split(buffer)
        for sentence in sentences[:-1]:
            sentence = sentence.strip()
            if sentence:
                logger.debug("LLM -> TTS: '%s'", sentence[:60])
                await sentence_queue.put(sentence)


def _tail_fragment(buffer: str) -> str:
    fragments = _SENTENCE_RE.split(buffer)
    return fragments[-1] if fragments else buffer


def _ollama_chat_endpoint(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/api"):
        return f"{normalized}/chat"
    return f"{normalized}/api/chat"
