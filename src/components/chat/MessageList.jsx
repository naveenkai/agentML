/**
 * MessageList — scrollable container that maps messages → MessageBubble.
 *
 * Two streams render here:
 *   1. messages[]  — finalized messages from prior turns
 *   2. streamingParts[] — the in-flight agent reply (only while
 *      isStreaming). Rendered as an extra "streaming" bubble below the
 *      last finalized message.
 *
 * Auto-scrolls to the bottom on every messages/streamingParts/isLoading
 * change.
 *
 * Empty state (no messages yet) shows the AgentML splash.
 */
import React, { useRef, useEffect } from "react";
import { AnimatePresence } from "framer-motion";
import MessageBubble from "./MessageBubble";
import ThinkingIndicator from "./ThinkingIndicator";
import useChatStore from "../../store/chatStore";
import logo from "../../logo.svg";

export default function MessageList({ messages, isLoading }) {
  const bottomRef = useRef(null);
  const streamingParts = useChatStore((s) => s.streamingParts);
  const isStreaming = useChatStore((s) => s.isStreaming);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading, streamingParts]);

  if (messages.length === 0 && !isLoading) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-gray-500 px-4">
        <img src={logo} alt="AgentML" className="w-14 h-14 rounded-xl mb-4" />
        <h2 className="text-lg font-medium text-gray-300 mb-2">AgentML</h2>
        <p className="text-center text-sm max-w-md leading-relaxed text-gray-500">
          Upload a CSV dataset to get started. The agent will analyze your
          data, build models, and generate visualizations through conversation.
        </p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="max-w-4xl mx-auto py-4 space-y-1">
        <AnimatePresence mode="popLayout">
          {messages.map((msg) => (
            <MessageBubble key={msg.id} message={msg} />
          ))}
        </AnimatePresence>

        {/* Streaming parts — shown before agent message is finalized */}
        {isStreaming && streamingParts.length > 0 && (
          <MessageBubble
            message={{
              id: "streaming",
              role: "agent",
              parts: streamingParts,
            }}
            isStreaming
          />
        )}

        {isLoading && !isStreaming && <ThinkingIndicator />}
        {isStreaming && streamingParts.length === 0 && <ThinkingIndicator />}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
