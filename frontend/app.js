const API_BASE =
  window.location.protocol === "file:"
    ? "http://localhost:8000"
    : window.location.port === "3000"
      ? `${window.location.protocol}//${window.location.hostname}:8000`
      : "";

const state = {
  sessionId: crypto.randomUUID(),
  mediaRecorder: null,
  mediaStream: null,
  chunks: [],
  isBusy: false,
  isRecording: false,
  isPreparingRecording: false,
  stopAfterStart: false,
  audioPlayer: null,
  audioUrl: null,
  recordStartedAt: 0,
  recordTicker: null,
  activePointerId: null,
};

const transcriptEl = document.getElementById("transcript");
const emptyStateEl = document.getElementById("emptyState");
const textForm = document.getElementById("textForm");
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const recordButton = document.getElementById("recordButton");
const resetButton = document.getElementById("resetButton");
const statusText = document.getElementById("statusText");
const healthBadge = document.getElementById("healthBadge");
const sessionBadge = document.getElementById("sessionBadge");
const recordHint = document.getElementById("recordHint");
const recordMeta = document.getElementById("recordMeta");
const template = document.getElementById("messageTemplate");

window.addEventListener("load", () => {
  updateSessionBadge();
  bindEvents();
  updateControls();
  checkHealth();
});

function bindEvents() {
  textForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = messageInput.value.trim();
    if (!text || state.isBusy || state.isRecording || state.isPreparingRecording) return;
    messageInput.value = "";
    await sendTextTurn(text);
  });

  resetButton.addEventListener("click", async () => {
    if (state.isBusy || state.isRecording || state.isPreparingRecording) return;
    await resetSession();
  });

  recordButton.addEventListener("pointerdown", async (event) => {
    event.preventDefault();
    if (state.isBusy || state.isRecording || state.isPreparingRecording) return;
    state.activePointerId = event.pointerId;
    recordButton.setPointerCapture(event.pointerId);
    await startRecording();
  });

  recordButton.addEventListener("pointerup", (event) => {
    if (state.activePointerId !== event.pointerId) return;
    releaseRecordingGesture();
  });

  recordButton.addEventListener("pointercancel", () => {
    releaseRecordingGesture();
  });

  recordButton.addEventListener("lostpointercapture", () => {
    releaseRecordingGesture();
  });

  recordButton.addEventListener("keydown", async (event) => {
    if (event.repeat) return;
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    if (state.isBusy || state.isRecording || state.isPreparingRecording) return;
    await startRecording();
  });

  recordButton.addEventListener("keyup", (event) => {
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    releaseRecordingGesture();
  });
}

async function checkHealth() {
  try {
    const response = await fetch(apiUrl("/api/health"));
    const payload = await parseJson(response);
    healthBadge.textContent = `Backend ready | ${payload.ollama_model}`;
    setStatus("Ready");
  } catch (error) {
    healthBadge.textContent = "Backend unavailable";
    setStatus(error.message);
  }
}

async function sendTextTurn(text) {
  appendMessage("user", text, "text");
  const pending = appendMessage("system", "Generating a reply...", "pipeline");
  setBusy(true, "Sending text");

  try {
    const response = await fetch(apiUrl("/api/chat"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, message: text }),
    });
    const payload = await parseJson(response);
    pending.remove();
    appendAssistantTurn(payload);
    setStatus(payload.warning ? "Reply ready without audio" : "Reply ready");
  } catch (error) {
    pending.remove();
    appendMessage("system", `Request failed: ${error.message}`, "error");
    setStatus("Request failed");
  } finally {
    setBusy(false, "Idle");
  }
}

async function sendVoiceTurn(blob) {
  const pending = appendMessage("system", "Uploading audio and transcribing...", "voice turn");
  setBusy(true, "Transcribing voice");

  const formData = new FormData();
  formData.append("session_id", state.sessionId);
  formData.append("audio", blob, "recording.webm");

  try {
    const response = await fetch(apiUrl("/api/voice-turn"), {
      method: "POST",
      body: formData,
    });
    const payload = await parseJson(response);
    pending.remove();
    appendMessage("user", payload.user_text, "voice");
    appendAssistantTurn(payload);
    setStatus(payload.warning ? "Reply ready without audio" : "Voice turn complete");
  } catch (error) {
    pending.remove();
    appendMessage("system", `Voice request failed: ${error.message}`, "error");
    setStatus("Voice request failed");
  } finally {
    setBusy(false, "Idle");
  }
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    appendMessage("system", "This browser cannot capture microphone audio.", "unsupported");
    setStatus("Recording unsupported");
    return;
  }

  state.isPreparingRecording = true;
  state.stopAfterStart = false;
  updateControls();
  setStatus("Waiting for microphone");
  recordHint.textContent = "Waiting for permission";
  recordMeta.textContent = "Allow mic access to start recording.";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = pickRecordingMimeType();
    state.chunks = [];
    state.mediaStream = stream;
    state.mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

    state.mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) state.chunks.push(event.data);
    });

    state.mediaRecorder.addEventListener(
      "stop",
      async () => {
        stopRecordTicker();
        stream.getTracks().forEach((track) => track.stop());
        state.mediaStream = null;
        state.isRecording = false;
        updateControls();

        const blobType = mimeType || state.mediaRecorder.mimeType || "audio/webm";
        const blob = new Blob(state.chunks, { type: blobType });
        state.chunks = [];
        state.mediaRecorder = null;

        recordHint.textContent = "Hold to talk";
        recordMeta.textContent = "Browser mic ready";

        if (blob.size > 0) {
          await sendVoiceTurn(blob);
        }
      },
      { once: true },
    );

    state.mediaRecorder.start(200);
    state.isRecording = true;
    state.recordStartedAt = Date.now();
    startRecordTicker();
    setStatus("Recording");
    recordHint.textContent = "Recording";
    recordMeta.textContent = "Release to send the voice turn.";

    if (state.stopAfterStart) {
      stopRecording();
    }
  } catch (error) {
    appendMessage("system", `Microphone error: ${error.message}`, "error");
    setStatus("Microphone error");
    recordHint.textContent = "Hold to talk";
    recordMeta.textContent = "Browser mic unavailable";
  } finally {
    state.isPreparingRecording = false;
    updateControls();
  }
}

function releaseRecordingGesture() {
  if (state.isPreparingRecording && !state.isRecording) {
    state.stopAfterStart = true;
    return;
  }

  if (state.isRecording) {
    stopRecording();
  }
}

function stopRecording() {
  if (!state.mediaRecorder || state.mediaRecorder.state === "inactive") return;
  setStatus("Uploading audio");
  recordHint.textContent = "Uploading";
  recordMeta.textContent = "Sending the voice turn to the backend.";
  state.mediaRecorder.stop();
}

async function resetSession() {
  const previousSession = state.sessionId;

  try {
    await fetch(apiUrl("/api/session/reset"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: previousSession }),
    });
  } catch {
    // Best-effort cleanup. Frontend still rotates the local session id.
  }

  state.sessionId = crypto.randomUUID();
  updateSessionBadge();
  transcriptEl.innerHTML = "";
  transcriptEl.append(emptyStateEl);
  toggleEmptyState();
  appendMessage("system", "Started a fresh session.", "session");
  setStatus("Session reset");
}

function appendAssistantTurn(payload) {
  const messageEl = appendMessage(
    "assistant",
    payload.assistant_text,
    latencyLabel(payload.llm_latency_ms, payload.stt_latency_ms, payload.emotion),
    payload.warning ? normalizeServiceMessage(payload.warning) : "",
  );

  if (payload.audio_base64 && payload.audio_mime_type) {
    attachAudioDownload(messageEl, payload.audio_base64, payload.audio_mime_type);
    playAudio(payload.audio_base64, payload.audio_mime_type);
  }
}

function appendMessage(role, text, note, warning = "") {
  const fragment = template.content.cloneNode(true);
  const article = fragment.querySelector(".message-card");
  const avatar = fragment.querySelector(".message-avatar");
  const roleEl = fragment.querySelector(".message-role");
  const noteEl = fragment.querySelector(".message-note");
  const contentEl = fragment.querySelector(".message-content");
  const actionsEl = fragment.querySelector(".message-actions");
  const warningEl = fragment.querySelector(".message-warning");

  article.classList.add(role);
  roleEl.textContent = roleLabel(role);
  noteEl.textContent = note;
  contentEl.textContent = text;
  actionsEl.hidden = role !== "assistant";

  if (warning) {
    warningEl.hidden = false;
    warningEl.textContent = warning;
  }

  avatar.textContent = avatarLabel(role);
  transcriptEl.appendChild(fragment);
  toggleEmptyState();
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  return transcriptEl.lastElementChild;
}

function toggleEmptyState() {
  const hasMessages = transcriptEl.querySelector(".message-card");
  if (emptyStateEl) {
    emptyStateEl.hidden = Boolean(hasMessages);
  }
}

function attachAudioDownload(messageEl, audioBase64, mimeType) {
  const actionsEl = messageEl.querySelector(".message-actions");
  const buttonEl = messageEl.querySelector(".message-action-button");
  if (!actionsEl || !buttonEl) return;

  actionsEl.hidden = false;
  buttonEl.onclick = () => downloadAssistantAudio(audioBase64, mimeType);
}

function playAudio(audioBase64, mimeType) {
  stopAudioPlayback();

  const blob = base64ToBlob(audioBase64, mimeType);
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  state.audioPlayer = audio;
  state.audioUrl = url;
  audio.addEventListener(
    "ended",
    () => {
      stopAudioPlayback();
      setStatus("Playback complete");
    },
    { once: true },
  );

  audio.play().catch((error) => {
    setStatus(`Autoplay blocked: ${error.message}`);
  });
}

function stopAudioPlayback() {
  if (state.audioPlayer) {
    state.audioPlayer.pause();
    state.audioPlayer = null;
  }

  if (state.audioUrl) {
    URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = null;
  }
}

function pickRecordingMimeType() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  return candidates.find((value) => MediaRecorder.isTypeSupported(value)) || "";
}

function startRecordTicker() {
  stopRecordTicker();
  state.recordTicker = window.setInterval(() => {
    const elapsedMs = Date.now() - state.recordStartedAt;
    recordMeta.textContent = `Captured ${formatDuration(elapsedMs)} of audio.`;
  }, 120);
}

function stopRecordTicker() {
  if (state.recordTicker) {
    window.clearInterval(state.recordTicker);
    state.recordTicker = null;
  }
}

function latencyLabel(llmLatency, sttLatency, emotion) {
  const parts = [];
  if (typeof sttLatency === "number") parts.push(`STT ${Math.round(sttLatency)} ms`);
  if (typeof llmLatency === "number") parts.push(`LLM ${Math.round(llmLatency)} ms`);
  if (typeof emotion === "string" && emotion) parts.push(`tone ${emotion}`);
  return parts.length ? parts.join(" | ") : "response";
}

function roleLabel(role) {
  if (role === "user") return "You";
  if (role === "assistant") return "Assistant";
  return "System";
}

function avatarLabel(role) {
  if (role === "user") return "U";
  if (role === "assistant") return "AI";
  return "SYS";
}

function updateSessionBadge() {
  sessionBadge.textContent = `Session ${state.sessionId.slice(0, 8)}`;
}

function updateControls() {
  const disabled = state.isBusy || state.isPreparingRecording;
  sendButton.disabled = disabled || state.isRecording;
  resetButton.disabled = disabled || state.isRecording;
  messageInput.disabled = disabled || state.isRecording;
  recordButton.disabled = state.isBusy;
  recordButton.classList.toggle("is-recording", state.isRecording);
  recordButton.classList.toggle("is-busy", state.isPreparingRecording || state.isBusy);
}

function setBusy(nextBusy, status) {
  state.isBusy = nextBusy;
  updateControls();
  setStatus(status);
}

function setStatus(text) {
  statusText.textContent = text;
}

async function parseJson(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(normalizeServiceMessage(payload.detail || payload) || `HTTP ${response.status}`);
  }
  return payload;
}

function normalizeServiceMessage(value) {
  if (!value) return "";

  if (typeof value === "object") {
    if (typeof value.message === "string") return normalizeServiceMessage(value.message);
    if (typeof value.detail === "string") return normalizeServiceMessage(value.detail);
    return JSON.stringify(value);
  }

  if (typeof value !== "string") {
    return String(value);
  }

  if (value.includes("quota_exceeded") || value.includes("credits remaining")) {
    return "ElevenLabs quota is exhausted. Text replies still work, but audio playback is unavailable.";
  }

  if (value.length > 220) {
    return `${value.slice(0, 217)}...`;
  }

  return value;
}

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

function formatDuration(milliseconds) {
  const seconds = Math.floor(milliseconds / 1000);
  const tenths = Math.floor((milliseconds % 1000) / 100);
  return `${seconds}.${tenths}s`;
}

function base64ToBlob(base64, mimeType) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Blob([bytes], { type: mimeType });
}

function downloadAssistantAudio(audioBase64, mimeType) {
  const blob = base64ToBlob(audioBase64, mimeType);
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = assistantAudioFilename(mimeType);
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function assistantAudioFilename(mimeType) {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const extension = mimeType === "audio/mpeg" ? "mp3" : mimeTypeToExtension(mimeType);
  return `assistant-reply-${stamp}.${extension}`;
}

function mimeTypeToExtension(mimeType) {
  if (mimeType === "audio/wav") return "wav";
  if (mimeType === "audio/ogg") return "ogg";
  if (mimeType === "audio/basic") return "au";
  if (mimeType === "audio/L16") return "pcm";
  return "bin";
}
