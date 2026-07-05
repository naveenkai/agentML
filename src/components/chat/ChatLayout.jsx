/**
 * ChatLayout — the main chat panel.
 *
 * Composes (top to bottom):
 *   <header>                — logo, current filename, settings button
 *   <PipelineProgress>      — 5-step pipeline indicator (hidden when idle)
 *   connection/read-only/error banners (animated, dismissible)
 *   <MessageList>           — scrollable message stream
 *   <ChatInput>             — textarea + drag-drop CSV + model selector
 *   <SettingsModal>         — API keys, persona, Ollama URL
 *
 * Side effects:
 *   - Auto-connects the WebSocket whenever sessionId becomes non-null
 *   - Translates backend error strings to friendly UI text via useMemo
 */
import React, { useState, useEffect, useMemo } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Settings, X, RefreshCw, AlertTriangle } from "lucide-react";
import useChatStore from "../../store/chatStore";
import logo from "../../logo.svg";
import MessageList from "./MessageList";
import ChatInput from "./ChatInput";
import SettingsModal from "../shared/SettingsModal";
import PipelineProgress from "../pipeline/PipelineProgress";

export default function ChatLayout() {
  const [showSettings, setShowSettings] = useState(false);

  const messages = useChatStore((s) => s.messages);
  const isLoading = useChatStore((s) => s.isLoading);
  const error = useChatStore((s) => s.error);
  const sessionId = useChatStore((s) => s.sessionId);
  const fileName = useChatStore((s) => s.fileName);
  const currentStage = useChatStore((s) => s.currentStage);
  const wsStatus = useChatStore((s) => s.wsStatus);
  const isReadOnly = useChatStore((s) => s.isReadOnly);
  // settings and setSettings removed — mode toggle eliminated
  const isStreaming = useChatStore((s) => s.isStreaming);
  const sendMessageWS = useChatStore((s) => s.sendMessageWS);
  const uploadFile = useChatStore((s) => s.uploadFile);
  const connectWS = useChatStore((s) => s.connectWS);
  const stopAgent = useChatStore((s) => s.stopAgent);
  const clearError = () => useChatStore.setState({ error: null });

  // Friendly error messages for common issues
  const friendlyError = useMemo(() => {
    if (!error) return null;
    const lower = error.toLowerCase();

    // API authentication errors
    if (
      lower.includes("invalid api key") ||
      lower.includes("incorrect api key") ||
      lower.includes("authentication") ||
      lower.includes("401")
    )
      return "Invalid API key. Please check your key in Settings.";

    if (lower.includes("rate limit") || lower.includes("429"))
      return "Rate limited. Please wait a moment and try again.";

    if (lower.includes("insufficient") || lower.includes("quota"))
      return "API quota exceeded. Check your billing.";

    // Kernel/execution errors (NOT API key errors)
    if (
      lower.includes("invalid signature") ||
      lower.includes("ids|msg") ||
      lower.includes("kernel error") ||
      lower.includes("zmq")
    )
      return "Code execution engine error. The system will retry automatically.";

    // OpenAI message format errors (orphaned tool_calls)
    if (lower.includes("tool_calls") || lower.includes("tool messages responding"))
      return "A pipeline error occurred. Please try sending your message again.";

    // Generic API 400 errors — show a clean message, not raw JSON
    if (lower.includes("error code: 400") || lower.includes("badrequest"))
      return "The AI service returned an error. Please try again.";

    return error;
  }, [error]);

  // Connect WebSocket when session is active
  useEffect(() => {
    if (sessionId) {
      connectWS(sessionId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  const handleSend = (text) => {
    sendMessageWS(text);
  };

  const handleUpload = (files) => {
    uploadFile(files);
  };

  return (
    <div className="h-full flex flex-col bg-gray-950">
      {/* Header */}
      <header className="flex items-center justify-between px-4 py-3 border-b border-gray-800 bg-gray-900">
        <div className="flex items-center gap-3 pl-10 lg:pl-0">
          <img src={logo} alt="AgentML" className="w-8 h-8 rounded-lg" />
          <div>
            <h1 className="text-base font-semibold text-gray-200">AgentML</h1>
            {fileName && (
              <p className="text-xs text-gray-400">{fileName}</p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowSettings(true)}
            className="p-2 text-gray-400 hover:text-white hover:bg-gray-800 rounded-lg transition-colors"
            title="Settings"
          >
            <Settings className="w-5 h-5" />
          </button>
        </div>
      </header>

      {/* Pipeline Progress */}
      <PipelineProgress currentStage={currentStage} />

      {/* Connection status banner */}
      <AnimatePresence>
        {wsStatus === "error" && sessionId && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="flex items-center justify-between px-4 py-1.5 bg-amber-950/50 border-b border-amber-900 text-amber-300 text-xs overflow-hidden"
          >
            <span>Connection lost. Trying to reconnect...</span>
            <button
              onClick={() => connectWS(sessionId)}
              className="flex items-center gap-1 px-2 py-0.5 bg-amber-800 rounded text-amber-200 hover:bg-amber-700 transition-colors"
            >
              <RefreshCw className="w-3 h-3" />
              Retry
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Read-only session banner */}
      <AnimatePresence>
        {isReadOnly && sessionId && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="flex items-center gap-2 px-4 py-2 bg-amber-950/40 border-b border-amber-900/50 text-amber-300 text-xs overflow-hidden"
          >
            <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
            <span>Session expired — you can discuss previous insights here. Re-upload your data to run code again.</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error banner */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="flex items-center justify-between px-4 py-2 bg-red-950/50 border-b border-red-900 text-red-300 text-sm overflow-hidden"
          >
            <span>{friendlyError}</span>
            <button onClick={clearError} className="p-0.5 hover:text-red-100 transition-colors">
              <X className="w-4 h-4" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Messages */}
      <MessageList messages={messages} isLoading={isLoading} />

      {/* Input */}
      <ChatInput
        onSend={handleSend}
        onUpload={handleUpload}
        onStop={stopAgent}
        isLoading={isLoading}
        isStreaming={isStreaming}
        hasSession={!!sessionId}
      />

      {/* Settings Modal */}
      <SettingsModal
        isOpen={showSettings}
        onClose={() => setShowSettings(false)}
      />
    </div>
  );
}
