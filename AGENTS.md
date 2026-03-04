# ElevenLabs Voice Assistant - Project Memory

## Project Overview
Browser-driven voice assistant with an ElevenLabs backend and an external Ollama server.
Architecture: browser microphone/text input -> FastAPI backend -> ElevenLabs STT -> Ollama -> ElevenLabs TTS -> browser audio playback.

## Architecture
```
[Frontend - browser UI]
     |
[FastAPI backend]
     |- STT: ElevenLabs Scribe
     |- LLM: external Ollama server
     `- TTS: ElevenLabs
     |
[Frontend playback]
```

## Directory Structure
```
ElevenLabs voice assistant/
|-- .env
|-- .dockerignore
|-- AGENTS.md
|-- Dockerfile
|-- docker-compose.yml
|-- config.py
|-- main.py
|-- requirements.txt
|-- server.py
|-- frontend/
|   |-- Dockerfile
|   |-- app.js
|   |-- index.html
|   |-- nginx.conf
|   `-- styles.css
`-- pipeline/
    |-- __init__.py
    |-- emotion.py
    |-- llm.py
    |-- orchestrator.py
    |-- ser.py
    |-- stt.py
    |-- tts.py
    `-- vad.py
```

## Key Components
- **server.py**: FastAPI backend for text and voice turns
- **frontend/**: static browser UI served by nginx
- **pipeline/emotion.py**: emotion detection (text heuristics + audio), conversational reply mapping
- **pipeline/ser.py**: SpeechEmotionRecognizer — prosodic feature analysis (RMS, F0, speaking rate, spectral centroid) via numpy/scipy; no ML model
- **pipeline/stt.py**: ElevenLabs Scribe transcription for mic buffers and uploaded files
- **pipeline/llm.py**: Ollama chat client with per-session conversation history
- **pipeline/tts.py**: ElevenLabs synthesis for browser playback and local PCM playback
- **main.py**: local CLI entrypoint for direct microphone/speaker mode

## Technology Stack
- Python 3.11+
- `fastapi` + `uvicorn` for backend HTTP API
- `httpx` for Ollama requests
- `elevenlabs` for STT/TTS
- `numpy` + `scipy` for prosodic speech emotion recognition (SER)
- `nginx` for the frontend container
- `MediaRecorder` and `Audio` APIs in the browser frontend

## Configuration
```
ELEVENLABS_API_KEY=...
ELEVENLABS_VOICE_ID=pNInz6obpgDQGcFmaJgB
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=mistral:latest
API_PORT=8000
DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434
```

## Docker
- `docker compose up --build` starts `backend` and `frontend`.
- The backend expects Ollama to already be running outside Docker.
- On Rancher Desktop, use `DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434` and do not add a Docker Desktop-style `host-gateway` mapping.
- Frontend is exposed on `http://localhost:3000`.
- Backend API is exposed on `http://localhost:8000`.

## Development Notes
- Use the browser frontend for mic input and audio playback when running in containers.
- `main.py` still exists for direct local CLI experiments, but the main product path is now browser -> backend.
- ElevenLabs STT/TTS costs and quotas still apply.

## Change Log
| Date | Author | Changes |
|------|--------|---------|
| 2026-03-03 | Claude | Initial project setup, full pipeline architecture |
| 2026-03-03 | Codex | Switched LLM runtime from Anthropic API to local Ollama |
| 2026-03-03 | Codex | Added FastAPI backend, browser frontend, and Docker setup for external Ollama |
| 2026-03-03 | Codex | Adjusted container networking notes for Rancher Desktop host Ollama access |
| 2026-03-04 | Claude | Added prosodic SER (pipeline/ser.py); emotion-aware pipeline with conversational reply mapping; removed kitty easter egg and tts-ab test artifacts |
