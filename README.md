# Voice Chat Studio

A browser-based voice assistant that listens to how you sound — not just what you say — and responds with matching emotion.

You speak into your browser. Your speech goes to ElevenLabs for transcription. A local Ollama model generates a reply. ElevenLabs speaks the reply back in a voice tuned to the emotional context of the conversation.

---

## What it does

- **Voice input** — press and hold the mic button in the browser to record
- **Speech-to-text** — ElevenLabs Scribe transcribes your audio, including audio events like laughter or crying
- **Emotion detection** — prosodic features (pitch, energy, speaking rate, spectral brightness) are extracted from your voice to understand how you sound, not just what you said
- **Emotion-aware replies** — the LLM is instructed to respond with an appropriate tone: calm if you sound angry, supportive if you sound sad, celebratory if you sound excited, and so on
- **Text-to-speech** — ElevenLabs synthesizes the reply with voice settings and audio style tags tuned to the reply emotion
- **Text fallback** — you can also type messages if you don't want to use the microphone
- **Conversation memory** — the LLM keeps track of the conversation history within a session

---

## Requirements

- [Docker](https://docs.docker.com/get-docker/) (or Rancher Desktop)
- [Ollama](https://ollama.com/) running locally with at least one model pulled, e.g. `ollama pull mistral`
- An [ElevenLabs](https://elevenlabs.io/) account and API key

---

## Setup

**1. Clone the repo and enter the directory**

```bash
git clone <repo-url>
cd "ElevenLabs voice assistant"
```

**2. Create a `.env` file**

```bash
cp .env.example .env   # if provided, otherwise create it manually
```

Minimum required contents:

```env
ELEVENLABS_API_KEY=your_api_key_here
```

Optional overrides:

```env
ELEVENLABS_VOICE_ID=yMBZR4SLoc24wOJLWAB2   # ElevenLabs voice ID
ELEVENLABS_TTS_MODEL=eleven_v3              # TTS model
OLLAMA_MODEL=mistral:latest                 # any model you have pulled
DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434  # Ollama URL from inside Docker
```

**3. Make sure Ollama is running**

```bash
ollama serve          # if not already running as a service
ollama pull mistral   # or whichever model you set in OLLAMA_MODEL
```

**4. Start the app**

```bash
docker compose up --build
```

Then open [http://localhost:3000](http://localhost:3000) in your browser.

---

## Usage

**Voice turn**
1. Click and hold the mic button
2. Speak your message
3. Release — the app transcribes, thinks, and replies with audio

**Text turn**
- Type in the text area and click Send

**New session**
- Click "New session" to clear conversation history and start fresh

---

## Changing the voice

Find a voice you like on [ElevenLabs voices](https://elevenlabs.io/voice-lab), copy its ID, and set it in your `.env`:

```env
ELEVENLABS_VOICE_ID=your_chosen_voice_id
```

Then restart the backend: `docker compose up --build`.

---

## Architecture

```
Browser (mic / text input)
    |
FastAPI backend (server.py)
    |-- ElevenLabs Scribe  →  transcript + audio events
    |-- SER (pipeline/ser.py)  →  prosodic emotion from voice
    |-- Emotion mapping (pipeline/emotion.py)  →  reply tone
    |-- Ollama (local)  →  LLM response
    `-- ElevenLabs TTS  →  audio reply
    |
Browser (audio playback)
```

The LLM and TTS never leave your machine except for the ElevenLabs API calls. Ollama runs entirely locally.

---

## Ports

| Service  | URL                          |
|----------|------------------------------|
| Frontend | http://localhost:3000        |
| Backend  | http://localhost:8000        |
| Health   | http://localhost:8000/api/health |

---

## Networking note (Rancher Desktop / Docker Desktop)

Ollama runs on your host machine, not inside Docker. The backend container reaches it via `host.docker.internal`. If `ollama serve` is bound to `127.0.0.1` only, you may need to bind it to `0.0.0.0`:

```bash
OLLAMA_HOST=0.0.0.0 ollama serve
```

---

## Running locally without Docker

If you want to run the backend directly (e.g. for development):

```bash
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

For the CLI mode (microphone + speaker, no browser):

```bash
python main.py
```

This requires a working microphone and audio output on your machine.
