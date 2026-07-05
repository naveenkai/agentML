/**
 * HTTP + WebSocket client.
 *
 * Every named export here corresponds to one backend endpoint. The
 * Zustand store (`src/store/chatStore.js`) is the only consumer.
 *
 * URL resolution:
 *   - API_BASE comes from REACT_APP_API_URL (see .env, default
 *     http://localhost:8002) so the CRA dev server (port 3000) talks to
 *     the FastAPI server (port 8002); falls back to window.location.origin
 *   - WS_BASE is derived by swapping http→ws unless overridden
 */
import axios from "axios";

// ── Base URLs ──────────────────────────────────────────────────────
const API_BASE = process.env.REACT_APP_API_URL || window.location.origin;
const WS_BASE = process.env.REACT_APP_WS_URL || API_BASE.replace(/^http/, "ws");

const api = axios.create({
  baseURL: `${API_BASE}/api`,
  headers: { "Content-Type": "application/json" },
  timeout: 30000, // 30s default timeout for all requests
});

// Response interceptor — normalize errors
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.code === "ECONNABORTED") {
      error.message = "Request timed out. Please check your connection and try again.";
    } else if (!error.response) {
      error.message = "Network error. Please check if the server is running.";
    }
    return Promise.reject(error);
  }
);

// ─── CSV Upload ───
export async function uploadCSV(file, sessionId = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (sessionId) formData.append("session_id", sessionId);
  const res = await api.post("/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data;
}

// ─── Multi-CSV Upload ───
export async function uploadMultipleCSV(files, sessionId = null) {
  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));
  if (sessionId) formData.append("session_id", sessionId);
  const res = await api.post("/upload-multiple", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data;
}

// ─── Chat (legacy HTTP fallback) ───
export async function sendMessage(sessionId, message) {
  const res = await api.post("/chat", {
    session_id: sessionId,
    message: message,
  });
  return res.data;
}

// ─── Settings ───
export async function updateSettings(settings) {
  const res = await api.post("/settings", {
    llm_provider: settings.llmProvider || "",
    anthropic_api_key: settings.anthropicApiKey || "",
    openai_api_key: settings.openaiApiKey || "",
    // autonomy_mode removed — unified smart mode
    persona: settings.persona || "normal",
    ollama_model: settings.ollamaModel || "qwen3:8b",
    ollama_base_url: settings.ollamaBaseUrl || "http://localhost:11434",
    model: settings.model || "",
  });
  return res.data;
}

export async function getSettings() {
  const res = await api.get("/settings");
  return res.data;
}

// ─── Models ───
export async function fetchAvailableModels() {
  const res = await api.get("/models/available");
  return res.data;
}

/**
 * Pull a recommended Ollama model, streaming NDJSON progress.
 * `onProgress(evt)` is called for each line ({status, completed, total}).
 * Resolves true if the pull reported success.
 */
export async function pullModel(name, onProgress) {
  const res = await fetch(`${API_BASE}/api/models/pull`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok || !res.body) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.detail || `Pull failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let ok = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const evt = JSON.parse(line);
        if (evt.status === "success") ok = true;
        if (evt.status && evt.status.startsWith("error")) throw new Error(evt.error || "pull error");
        onProgress?.(evt);
      } catch (e) {
        if (e.message && e.message !== "pull error") { /* ignore JSON parse noise */ } else throw e;
      }
    }
  }
  return ok;
}

// ─── Sessions ───
export async function createSession() {
  const res = await api.post("/sessions");
  return res.data;
}

export async function fetchSessions() {
  const res = await api.get("/sessions");
  return res.data.sessions;
}

export async function fetchSessionDetail(sessionId) {
  const res = await api.get(`/sessions/${sessionId}`);
  return res.data;
}

export async function deleteSessionApi(sessionId) {
  const res = await api.delete(`/sessions/${sessionId}`);
  return res.data;
}

export async function renameSessionApi(sessionId, name) {
  const res = await api.patch(`/sessions/${sessionId}`, { name });
  return res.data;
}

// ─── WebSocket ───
export function createWebSocket(sessionId) {
  return new WebSocket(`${WS_BASE}/ws/${sessionId}`);
}

export default api;
