/**
 * Zustand store — the single source of truth for the frontend.
 *
 * Sections in this file:
 *   1. Persisted settings (read/written to localStorage)
 *   2. Session list + current session metadata
 *   3. Messages (finalized) + streamingParts (in-flight agent reply)
 *   4. WebSocket lifecycle (connect, reconnect, disconnect, stop)
 *   5. Actions invoked by UI components
 *   6. _handleWSEvent — the switch statement that turns server events
 *      into state updates (the heart of the streaming UX)
 *   7. Legacy HTTP sendMessage (used only when WS fails)
 *
 * Architecture note: components subscribe to specific slices via the
 * `useChatStore(s => s.something)` selector pattern so we don't re-render
 * the whole app on every WebSocket event.
 */
import { create } from "zustand";

// ── API client wrappers (one per backend endpoint) ─────────────────
import {
  uploadCSV,
  uploadMultipleCSV,
  sendMessage,
  fetchSessions,
  fetchSessionDetail,
  deleteSessionApi,
  renameSessionApi,
  createWebSocket,
  createSession,
} from "../api/client";
import { getApiErrorMessage } from "../utils/apiError";

// Unique ID generator — avoids Date.now() collisions
let _idCounter = 0;
function _uniqueId(prefix = "") {
  _idCounter += 1;
  return `${prefix}${Date.now()}-${_idCounter}`;
}

const MAX_RECONNECT_ATTEMPTS = 5;

// Load settings from localStorage on init
function _loadPersistedSettings() {
  const defaults = {
    llmProvider: "ollama",
    anthropicApiKey: "",
    openaiApiKey: "",
    // autonomyMode removed — unified smart mode
    persona: "normal",
    model: "qwen3:8b",
    ollamaModel: "qwen3:8b",
    ollamaBaseUrl: "http://localhost:11434",
  };
  try {
    const saved = localStorage.getItem("agentml_settings");
    if (saved) {
      const parsed = JSON.parse(saved);
      return { ...defaults, ...parsed };
    }
  } catch {
    // Ignore parse errors
  }
  return defaults;
}

const useChatStore = create((set, get) => ({
  // ─── Settings (persisted to localStorage) ───
  settings: _loadPersistedSettings(),

  // ─── Sessions (sidebar) ───
  sessions: [],

  // ─── Current Session ───
  sessionId: null,
  fileName: null,
  datasetInfo: null,
  currentStage: "idle",
  stageHistory: [],

  // ─── Messages ───
  messages: [],

  // ─── Streaming State ───
  streamingParts: [],
  isStreaming: false,

  // ─── HITL ───

  // ─── UI ───
  isLoading: false,
  error: null,
  isReadOnly: false,

  // ─── WebSocket ───
  _ws: null,
  _wsReady: null, // Promise that resolves when WS connects
  _reconnectTimer: null,
  _reconnectAttempts: 0,
  _intentionalStop: false, // Suppress auto-reconnect during stop
  _stopped: false, // Ignore trailing agent events after a Stop (until next turn)
  wsStatus: "disconnected", // "disconnected" | "connecting" | "connected" | "error"

  // ═══════════════════ Actions ═══════════════════

  setSettings: (newSettings) =>
    set((state) => {
      const merged = { ...state.settings, ...newSettings };
      try {
        localStorage.setItem("agentml_settings", JSON.stringify(merged));
      } catch {
        // Ignore storage errors
      }
      return { settings: merged };
    }),

  // ─── Session Management ───

  loadSessions: async () => {
    try {
      const sessions = await fetchSessions();
      set({ sessions });
    } catch (err) {
      console.error("Failed to load sessions:", err);
    }
  },

  switchSession: async (sessionId) => {
    const { disconnectWS } = get();
    disconnectWS();

    try {
      const data = await fetchSessionDetail(sessionId);
      const session = data.session;
      const messages = data.messages.map((m) => ({
        id: m.id,
        role: m.role,
        parts: m.parts,
        timestamp: m.timestamp,
      }));

      set({
        sessionId: sessionId,
        fileName: session.file_name,
        datasetInfo: session.dataset_info,
        currentStage: "idle",   // Always idle when switching — don't resume pipeline
        stageHistory: [],
        messages,
        streamingParts: [],
        isStreaming: false,
        isReadOnly: data.is_read_only || false,
        error: null,
        _stopped: false,
      });
    } catch (err) {
      console.error("Failed to switch session:", err);
      set({ error: "Failed to load session" });
    }
  },

  deleteSession: async (sessionId) => {
    try {
      await deleteSessionApi(sessionId);
      const { sessionId: currentId, loadSessions } = get();
      if (currentId === sessionId) {
        set({
          sessionId: null,
          fileName: null,
          datasetInfo: null,
          messages: [],
          currentStage: "idle",
          stageHistory: [],
        });
      }
      await loadSessions();
    } catch (err) {
      console.error("Failed to delete session:", err);
    }
  },

  renameSession: async (sessionId, name) => {
    const trimmed = (name || "").trim();
    if (!trimmed) return;
    try {
      await renameSessionApi(sessionId, trimmed);
      await get().loadSessions();
    } catch (err) {
      console.error("Failed to rename session:", err);
    }
  },

  newChat: () => {
    const { disconnectWS } = get();
    disconnectWS();
    set({
      sessionId: null,
      fileName: null,
      datasetInfo: null,
      messages: [],
      streamingParts: [],
      isStreaming: false,
      currentStage: "idle",
      stageHistory: [],
      isLoading: false,
      isReadOnly: false,
      error: null,
    });
  },

  // ─── File Upload ───

  uploadFile: async (files) => {
    // Normalize: accept single file or array
    const fileList = Array.isArray(files) ? files : [files];
    set({ isLoading: true, error: null });
    try {
      const currentSessionId = get().sessionId;

      if (fileList.length === 1) {
        // Single file — use original endpoint (handles both new session & append)
        const res = await uploadCSV(fileList[0], currentSessionId);
        const varLabel = res.var_name ? ` as \`${res.var_name}\`` : "";
        const uploadParts = [
          {
            type: "text",
            content: `**${res.file_name}** uploaded${varLabel} — ${res.shape[0].toLocaleString()} rows, ${res.shape[1]} columns.`,
          },
        ];
        // Include data preview (first 5 rows) if available
        if (res.preview && res.preview.length > 0) {
          uploadParts.push({
            type: "data_preview",
            columns: res.columns || [],
            rows: res.preview.slice(0, 5),
            var_name: res.var_name,
          });
        }
        const uploadMsg = {
          id: _uniqueId("msg-"),
          role: "system",
          parts: uploadParts,
          timestamp: new Date().toISOString(),
        };

        if (currentSessionId) {
          // Appending to existing session — keep existing messages
          set((state) => ({
            sessionId: res.session_id,
            fileName: res.file_name,
            datasetInfo: res.dataset_info,
            messages: [...state.messages, uploadMsg],
            isLoading: false,
          }));
        } else {
          // New session — fresh messages
          set({
            sessionId: res.session_id,
            fileName: res.file_name,
            datasetInfo: res.dataset_info,
            currentStage: "idle",
            messages: [uploadMsg],
            isLoading: false,
          });
        }
        get().loadSessions();
        return res;
      } else {
        // Multiple files — use multi-upload endpoint
        const res = await uploadMultipleCSV(fileList, currentSessionId);
        const fileSummaries = res.files
          .map((f) => `**${f.file_name}** → \`${f.var_name}\` (${f.shape[0]} rows, ${f.shape[1]} cols)`)
          .join("\n- ");
        set({
          sessionId: res.session_id,
          fileName: res.files[0]?.file_name || null,
          datasetInfo: res.dataset_info,
          currentStage: "idle",
          messages: [
            {
              id: _uniqueId("msg-"),
              role: "system",
              parts: [
                {
                  type: "text",
                  content: `${res.files.length} files uploaded:\n- ${fileSummaries}`,
                },
              ],
              timestamp: new Date().toISOString(),
            },
          ],
          isLoading: false,
        });
        get().loadSessions();
        return res;
      }
    } catch (err) {
      const msg = getApiErrorMessage(err, "Upload failed");
      set({ error: msg, isLoading: false });
      throw err;
    }
  },

  // ─── WebSocket ───

  connectWS: (sessionId) => {
    const { _ws, disconnectWS } = get();
    // Guard: if already connecting/connected to this session, skip
    if (_ws && (_ws.readyState === WebSocket.CONNECTING || _ws.readyState === WebSocket.OPEN)) {
      return;
    }
    if (_ws) disconnectWS();

    set({ wsStatus: "connecting" });

    const ws = createWebSocket(sessionId);

    // Create a promise that resolves when connection opens
    const readyPromise = new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        reject(new Error("WebSocket connection timeout"));
      }, 10000);

      ws.onopen = () => {
        clearTimeout(timeout);
        set({ wsStatus: "connected", _reconnectAttempts: 0 });
        resolve();
      };

      // Only reject on error if not yet open
      ws.onerror = (err) => {
        clearTimeout(timeout);
        console.error("WebSocket error:", err);
        set({ wsStatus: "error" });
        reject(err);
      };
    });

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        get()._handleWSEvent(data);
      } catch (err) {
        console.error("Failed to parse WS message:", err);
      }
    };

    ws.onclose = (event) => {
      // If we dropped mid-stream, flush the partial reply into a message so the
      // user's in-flight answer doesn't just vanish (the run is dead server-side;
      // it won't resume on reconnect). The server also persisted it, so a later
      // session reload shows the same content — no duplicate in this view.
      const { isStreaming, streamingParts, messages, _stopped } = get();
      if (isStreaming && streamingParts.length > 0 && !_stopped) {
        set({
          messages: [
            ...messages,
            {
              id: _uniqueId("partial-"),
              role: "agent",
              parts: [...streamingParts],
              timestamp: new Date().toISOString(),
            },
          ],
          streamingParts: [],
          isStreaming: false,
          isLoading: false,
        });
      }

      set({ _ws: null, wsStatus: "disconnected" });

      // Don't auto-reconnect if: intentional close (1000), session not found (4004), or stop in progress
      const isIntentional = event.code === 1000 || event.code === 4004 || get()._intentionalStop;
      const attempts = get()._reconnectAttempts;
      if (!isIntentional && attempts < MAX_RECONNECT_ATTEMPTS) {
        set({ wsStatus: "error" });
        // Exponential backoff: 1s, 2s, 4s, 8s, 16s
        const delay = Math.min(1000 * Math.pow(2, attempts), 16000);
        const timer = setTimeout(() => {
          const { sessionId: currentSession } = get();
          if (currentSession === sessionId) {
            set({ _reconnectAttempts: attempts + 1 });
            get().connectWS(sessionId);
          }
        }, delay);
        set({ _reconnectTimer: timer });
      }
    };

    set({ _ws: ws, _wsReady: readyPromise });
  },

  disconnectWS: () => {
    const { _ws, _reconnectTimer } = get();
    if (_reconnectTimer) clearTimeout(_reconnectTimer);
    if (_ws) {
      _ws.close(1000);
    }
    set({ _ws: null, _wsReady: null, _reconnectTimer: null, _reconnectAttempts: 0, wsStatus: "disconnected" });
  },

  stopAgent: () => {
    const { streamingParts, messages, sendWSMessage } = get();

    // 1. Immediately clear all streaming state — UI snaps to idle
    const partialParts = [...streamingParts];
    if (partialParts.length > 0) {
      const partialMsg = {
        id: _uniqueId("stopped-"),
        role: "agent",
        parts: partialParts,
        timestamp: new Date().toISOString(),
      };
      set({
        messages: [...messages, partialMsg],
        streamingParts: [],
        isStreaming: false,
        isLoading: false,
        error: null,
        _stopped: true,
      });
    } else {
      set({ isStreaming: false, isLoading: false, error: null, _stopped: true });
    }

    // 2. Send stop message to backend — no disconnect needed
    sendWSMessage({ type: "stop" });
  },

  sendWSMessage: (data) => {
    const { _ws } = get();
    if (_ws && _ws.readyState === WebSocket.OPEN) {
      _ws.send(JSON.stringify(data));
    }
  },

  // ─── Send Chat Message (WebSocket) ───

  // ─── Create Empty Session (no CSV) ───

  createEmptySession: async () => {
    try {
      const res = await createSession();
      set({
        sessionId: res.session_id,
        fileName: null,
        datasetInfo: null,
        currentStage: "idle",
        messages: [],
        streamingParts: [],
        isStreaming: false,
        error: null,
      });
      get().loadSessions();
      return res.session_id;
    } catch (err) {
      const msg = getApiErrorMessage(err, "Failed to create session");
      set({ error: msg });
      return null;
    }
  },

  sendMessageWS: async (text) => {
    let { sessionId } = get();

    // Auto-create session if none exists (no-upload chat)
    if (!sessionId) {
      sessionId = await get().createEmptySession();
      if (!sessionId) return; // Failed to create session
    }

    // Re-read state after potential session creation
    const { messages, _ws, connectWS, sendWSMessage } = get();

    // Ensure WebSocket is connected — wait for ready promise
    if (!_ws || _ws.readyState !== WebSocket.OPEN) {
      connectWS(sessionId);
      try {
        await get()._wsReady;
      } catch (err) {
        // Fallback to HTTP chat so AI still works without streaming
        get().sendMessage(text);
        return;
      }
    }

    sendWSMessage({ type: "chat", message: text });

    // Optimistically add user message
    const userMsg = {
      id: Date.now().toString(),
      role: "user",
      parts: [{ type: "text", content: text }],
      timestamp: new Date().toISOString(),
    };

    set({
      messages: [...messages, userMsg],
      streamingParts: [],
      isStreaming: true,
      isLoading: true,
      error: null,
      _stopped: false, // new turn — accept events again
    });
  },

  // ─── Send HITL Response ───

  sendHITLResponse: (action, text = "") => {
    const { sendWSMessage } = get();
    sendWSMessage({
      type: "hitl_response",
      response: { action, text },
    });
    set({ isLoading: true });
  },

  // ─── Handle WebSocket Events ───

  _handleWSEvent: (event) => {
    const type = event.type;
    const data = event.data || {};

    // After a Stop, drop trailing agent-output events from the cancelled run —
    // they'd otherwise repopulate streamingParts or append a ghost second
    // message on `done`. Control events still pass through; the flag clears when
    // the next turn is sent.
    if (
      get()._stopped &&
      !["stopped", "pong", "session_renamed", "error"].includes(type)
    ) {
      return;
    }

    switch (type) {
      case "user_echo":
        break;

      case "thinking":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            { type: "thinking", content: data.content, stage: event.stage },
          ],
        }));
        break;

      case "decision":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            {
              type: "decision",
              content: data.content,
              importance: data.importance || "normal",
              stage: event.stage,
            },
          ],
        }));
        break;

      case "code":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            {
              type: "code",
              code: data.code,
              result: data.result,
              description: data.description || "",
              stage: event.stage,
            },
          ],
        }));
        break;

      case "text":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            { type: "text", content: data.content, stage: event.stage },
          ],
        }));
        break;

      case "debate_turn":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            {
              type: "debate_turn",
              agent: data.agent,
              content: data.content,
              round: data.round,
              round_title: data.round_title || "",
              stage: event.stage || "debate",
            },
          ],
        }));
        break;

      case "debate_verdict":
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            {
              type: "debate_verdict",
              winner: data.winner,
              winner_team: data.winner_team,
              model_name: data.model_name || "",
              content: data.reasoning || "",
              stage: event.stage || "debate",
            },
          ],
        }));
        break;

      case "stage_update":
        set((state) => ({
          currentStage: data.stage,
          stageHistory: [...state.stageHistory, data.stage],
          streamingParts: [
            ...state.streamingParts,
            { type: "stage_update", stage: data.stage, progress: data.progress },
          ],
        }));
        break;

      case "hitl_request":
        set({ isLoading: false });
        set((state) => ({
          streamingParts: [
            ...state.streamingParts,
            {
              type: "hitl_request",
              question: data.question,
              options: data.options,
              context: data.context || "",
            },
          ],
        }));
        break;

      case "hitl_resume":
        set({ isLoading: true });
        break;

      case "error":
        set({ error: data.message, isLoading: false, isStreaming: false });
        break;

      case "done": {
        const { streamingParts, messages: currentMessages, loadSessions } =
          get();
        if (streamingParts.length > 0) {
          const agentMsg = {
            id: _uniqueId("agent-"),
            role: "agent",
            parts: streamingParts,
            timestamp: new Date().toISOString(),
          };
          set({
            messages: [...currentMessages, agentMsg],
            streamingParts: [],
            isStreaming: false,
            isLoading: false,
          });
        } else {
          set({ isStreaming: false, isLoading: false });
        }
        loadSessions();
        break;
      }

      case "session_renamed":
        // Auto-title generated by LLM — refresh sidebar
        get().loadSessions();
        break;

      case "ping":
        // Server heartbeat — respond with pong
        get().sendWSMessage({ type: "pong" });
        break;

      case "pong":
        break;

      default:
        break;
    }
  },

  // ─── Legacy HTTP Send (fallback) ───

  sendMessage: async (text) => {
    const { sessionId, messages } = get();
    if (!sessionId) {
      set({ error: "Please upload a dataset first." });
      return;
    }

    const userMsg = {
      id: Date.now().toString(),
      role: "user",
      parts: [{ type: "text", content: text }],
      timestamp: new Date().toISOString(),
    };

    set({
      messages: [...messages, userMsg],
      isLoading: true,
      error: null,
    });

    try {
      const res = await sendMessage(sessionId, text);
      const agentMsg = {
        id: _uniqueId("agent-"),
        role: "agent",
        parts: res.parts,
        timestamp: new Date().toISOString(),
      };
      set((state) => ({
        messages: [...state.messages, agentMsg],
        isLoading: false,
      }));
    } catch (err) {
      const msg = getApiErrorMessage(err, "Agent error");
      set({ error: msg, isLoading: false });
    }
  },
}));

export default useChatStore;
